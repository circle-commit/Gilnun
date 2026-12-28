"""Ingest Gilnun iOS TestFlight `.tar` field reports into a leak-free YOLO review & hard-example staging set.

Each report inside `gilnun_field_reports_*.tar` (exported from Gilnun Settings -> 리포트 묶음 내보내기)
contains:
- `manifest.json` (`tag`: `false_positive` | `false_negative` | `general`, `frames`, `decision`, `spokenGuide`)
- `frame_latest.jpg` (`540x960` portrait keyframe)
- `frame_latest.txt` (pre-populated 31-class YOLO normalized predictions `<cls> <cx> <cy> <w> <h>`)
- `context_01.jpg` ... `context_04.jpg` (preceding ~3s context keyframes)

Usage:
    .venv/bin/python scripts/ingest_field_reports.py \
        --inputs ~/Downloads/gilnun_field_reports_20261227_143000.tar \
        --out-dir datasets/field_reports
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision.thresholds import CLASS_CONFIDENCE_THRESHOLDS  # noqa: E402

ORDERED_CLASSES: list[str] = list(CLASS_CONFIDENCE_THRESHOLDS.keys())
VALID_TAGS: set[str] = {"false_positive", "false_negative", "general"}
TAG_PREFIX: dict[str, str] = {
    "false_positive": "FIELD_FP",
    "false_negative": "FIELD_FN",
    "general": "FIELD_GEN",
}


def _is_safe_relative_path(raw_name: str) -> bool:
    path = PurePosixPath(raw_name)
    if path.is_absolute() or not path.parts:
        return False
    return all(part not in ("", ".", "..") for part in path.parts)


def _iter_report_bundles_from_tar(tar_path: Path) -> list[dict[str, bytes]]:
    grouped: dict[str, dict[str, bytes]] = {}
    with tarfile.open(tar_path, mode="r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not _is_safe_relative_path(member.name):
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts) != 2 or not parts[0].startswith("report-"):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            grouped.setdefault(parts[0], {})[parts[1]] = extracted.read()
    return [grouped[key] for key in sorted(grouped)]


def _iter_report_bundles_from_dir(root_dir: Path) -> list[dict[str, bytes]]:
    candidates: list[Path] = []
    if (root_dir / "manifest.json").is_file():
        candidates.append(root_dir)
    else:
        candidates.extend(
            sorted(
                child
                for child in root_dir.iterdir()
                if child.is_dir() and child.name.startswith("report-") and (child / "manifest.json").is_file()
            )
        )
    bundles: list[dict[str, bytes]] = []
    for folder in candidates:
        files: dict[str, bytes] = {}
        for child in sorted(folder.iterdir()):
            if child.is_file():
                files[child.name] = child.read_bytes()
        bundles.append(files)
    return bundles


def ingest_reports(
    inputs: list[Path],
    out_dir: Path,
    include_context: bool = False,
) -> dict[str, Any]:
    """Unpack and deduplicate iOS field reports into `out_dir/<tag>/{images,predicted_labels}`."""

    out_dir.mkdir(parents=True, exist_ok=True)
    classes_txt = "\n".join(ORDERED_CLASSES) + "\n"

    seen_hashes: set[str] = set()
    tag_counts: Counter[str] = Counter()
    subject_counts_by_tag: dict[str, Counter[str]] = {tag: Counter() for tag in VALID_TAGS}
    ingested_records: list[dict[str, Any]] = []
    skipped_duplicates = 0

    all_bundles: list[dict[str, bytes]] = []
    for source in inputs:
        if source.is_dir():
            all_bundles.extend(_iter_report_bundles_from_dir(source))
        elif source.is_file():
            all_bundles.extend(_iter_report_bundles_from_tar(source))
        else:
            raise FileNotFoundError(f"Input path not found: {source}")

    for files in all_bundles:
        manifest_bytes = files.get("manifest.json")
        if not manifest_bytes:
            continue
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        raw_tag = str(manifest.get("tag", "general"))
        tag = raw_tag if raw_tag in VALID_TAGS else "general"

        latest_file = manifest.get("latestFrameFile") or "frame_latest.jpg"
        image_bytes = files.get(latest_file)
        if not image_bytes:
            continue

        digest = hashlib.sha256(image_bytes).hexdigest()[:16]
        dedup_key = f"{manifest.get('reportID', '')}:{digest}"
        if dedup_key in seen_hashes or digest in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(dedup_key)
        seen_hashes.add(digest)

        report_id = str(manifest.get("reportID") or f"report-{digest}")
        safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in report_id)
        stem = f"{TAG_PREFIX[tag]}_{safe_id}"

        bucket_dir = out_dir / tag
        images_dir = bucket_dir / "images"
        labels_dir = bucket_dir / "predicted_labels"
        manifests_dir = bucket_dir / "manifests"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        manifests_dir.mkdir(parents=True, exist_ok=True)
        (labels_dir / "classes.txt").write_text(classes_txt, encoding="utf-8")

        (images_dir / f"{stem}.jpg").write_bytes(image_bytes)
        yolo_file = str(manifest.get("yoloLabelFile") or "frame_latest.txt")
        yolo_bytes = files.get(yolo_file, b"")
        (labels_dir / f"{stem}.txt").write_bytes(yolo_bytes)
        (manifests_dir / f"{stem}.json").write_bytes(manifest_bytes)

        if include_context:
            ctx_dir = bucket_dir / "context" / stem
            for ctx_name in manifest.get("contextFrameFiles", []):
                ctx_bytes = files.get(ctx_name)
                if ctx_bytes and _is_safe_relative_path(str(ctx_name)):
                    ctx_dir.mkdir(parents=True, exist_ok=True)
                    (ctx_dir / PurePosixPath(str(ctx_name)).name).write_bytes(ctx_bytes)

        frames = manifest.get("frames") or []
        latest_decision = frames[-1].get("decision", {}) if frames else {}
        subject = latest_decision.get("subject")
        if subject:
            subject_counts_by_tag[tag][str(subject)] += 1

        tag_counts[tag] += 1
        ingested_records.append(
            {
                "stem": stem,
                "reportID": report_id,
                "tag": tag,
                "createdAt": manifest.get("createdAtISO8601"),
                "appVersion": manifest.get("appVersion"),
                "modelName": manifest.get("modelName"),
                "decisionAction": latest_decision.get("action"),
                "decisionSubject": subject,
                "spokenGuide": manifest.get("latestSpokenGuide"),
            }
        )

    summary: dict[str, Any] = {
        "totalIngested": len(ingested_records),
        "skippedDuplicates": skipped_duplicates,
        "countsByTag": {
            "false_positive": tag_counts["false_positive"],
            "false_negative": tag_counts["false_negative"],
            "general": tag_counts["general"],
        },
        "topSubjectsByTag": {
            tag: dict(counter.most_common(10))
            for tag, counter in subject_counts_by_tag.items()
            if counter
        },
        "classes": ORDERED_CLASSES,
        "records": ingested_records,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Gilnun iOS TestFlight `.tar` field reports.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more `gilnun_field_reports_*.tar` files or report directories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("datasets/field_reports"),
        help="Destination staging directory.",
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Also extract preceding ~3s `context_*.jpg` frames for temporal analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = ingest_reports(
        inputs=args.inputs,
        out_dir=args.out_dir,
        include_context=args.include_context,
    )
    counts = summary["countsByTag"]
    print(
        f"Ingested {summary['totalIngested']} field reports -> {args.out_dir} "
        f"(FP={counts['false_positive']}, FN={counts['false_negative']}, "
        f"general={counts['general']}, duplicates_skipped={summary['skippedDuplicates']})"
    )


if __name__ == "__main__":
    main()
