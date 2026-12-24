"""Harvest targeted v3 Nighttime/Rain + Indoor Anti-Hallucination & Wastebasket Delta (`EXT3_*`).

Addresses the exact failure slices identified on `yolo26m_31c_v2` across `indoor_test`, `ext_test`,
and real-world 01:33 AM Korean nighttime street testing:
1. `EXT3_BDD_*`  — Unseen BDD100K night / dawn-dusk / rainy / foggy street scenes specifically
                   prioritizing `traffic_light` (47.1% recall in v2), `truck` (36.1%), `bus` (64.7%),
                   `bicycle`, and `motorcycle`, with 9:16 portrait crops centered on signals & heavy vehicles.
2. `EXT3_COCO_*` — Unseen COCO `train2017` frames targeting two disjoint needs:
                   (a) Indoor clutter rooms (`vase`, `couch`, `bed`, `tv`, `sink`, `refrigerator`, `book`)
                       with valid indoor targets (`chair`, `table`, `carrier`, `person`, `dog`) and
                       ZERO `potted_plant` — directly suppressing the 147 indoor `potted_plant` FPs!
                   (b) Under-recalled street/furniture hazards (`truck`, `traffic_light`, `table`,
                       `chair`, `bench`, `carrier`, `bus`).
3. `EXT3_OID_*`  — Unseen Open Images V6/V7 frames prioritizing indoor/room `trash_bin` (`Waste container`,
                   0% indoor recall in v2), plus `table`, `chair`, `bench`, `carrier`, `truck`, `traffic_light`.

Guarantees 0% overlap and 0% test/val leakage by excluding every source ID already present across all splits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import itertools
import json
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_external_datasets as hed  # noqa: E402
import prepare_colab_finetune as pcf  # noqa: E402


CLASS_TO_ID = dict(pcf.CLASS_TO_ID)

# COCO indoor room distractor category IDs (vase=86, couch=63, bed=65, tv=72, microwave=78, oven=79, sink=81, refrigerator=82, book=84).
COCO_INDOOR_CLUTTER_CAT_IDS: set[int] = {63, 65, 72, 78, 79, 81, 82, 84, 86}
COCO_POTTED_PLANT_CAT_ID: int = 64

V3_COCO_QUOTAS: dict[str, int] = {
    "indoor_no_plant": 650,
    "truck": 240,
    "traffic_light": 240,
    "table": 240,
    "chair": 240,
    "bench": 220,
    "carrier": 220,
    "bus": 150,
}

V3_OID_QUOTAS: dict[str, int] = {
    "trash_bin": 420,
    "table": 200,
    "chair": 160,
    "bench": 160,
    "carrier": 160,
    "truck": 140,
    "traffic_light": 140,
}


def collect_existing_v3_source_ids(dataset_dir: Path) -> dict[str, set[str]]:
    """Collect every BDD, COCO, and Open Images source ID across all splits to guarantee zero leakage."""

    seen: dict[str, set[str]] = {"bdd": set(), "coco": set(), "oid": set()}
    images_root = dataset_dir / "images"
    if not images_root.exists():
        return seen

    for split_dir in images_root.iterdir():
        if not split_dir.is_dir():
            continue
        for p in split_dir.glob("*.jpg"):
            stem = p.stem
            base = stem[:-4] if stem.endswith("_PRT") else stem
            for pfx, key in (
                ("EXT_BDD_", "bdd"),
                ("EXT3_BDD_", "bdd"),
                ("EXT_COCO_", "coco"),
                ("EXTW_COCO_", "coco"),
                ("EXT3_COCO_", "coco"),
                ("NEG_COCO_T_", "coco"),
                ("NEG_COCO_V_", "coco"),
                ("EXT_OID_", "oid"),
                ("EXTW_OID_", "oid"),
                ("EXT3_OID_", "oid"),
            ):
                if base.startswith(pfx):
                    seen[key].add(base[len(pfx) :])
    return seen


def harvest_v3_night_bdd(
    dataset_dir: Path,
    work_dir: Path,
    seen_bdd: set[str],
    max_samples: int = 1250,
    workers: int = 24,
) -> int:
    marker = dataset_dir / ".ext3_bdd_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT3_BDD night signals & heavy vehicles already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [1/3] Harvesting Unseen BDD100K Night/Rain Signals & Heavy Vehicles (EXT3_BDD_*) ===", flush=True)
    samples_path = hed.download_file(
        "https://huggingface.co/datasets/dgural/bdd100k/resolve/main/samples.json",
        work_dir / "bdd100k_samples.json",
    )
    payload = json.loads(samples_path.read_text(encoding="utf-8"))

    candidates: list[tuple[int, float, dict]] = []
    for sample in payload.get("samples", []):
        rel_path = sample.get("filepath") or ""
        stem_id = Path(rel_path).stem
        if not stem_id or stem_id in seen_bdd:
            continue
        weather = (sample.get("weather") or {}).get("label", "")
        tod = (sample.get("timeofday") or {}).get("label", "")
        is_night = tod == "night"
        is_dusk = tod == "dawn/dusk"
        is_adverse = weather in {"rainy", "snowy", "foggy"}
        if not (is_night or is_dusk or is_adverse):
            continue

        dets = ((sample.get("detections") or {}).get("detections")) or []
        mapped_set: set[str] = set()
        for d in dets:
            mapped = hed.BDD_LABEL_MAP.get((d.get("label") or "").lower().strip())
            if mapped in CLASS_TO_ID:
                mapped_set.add(mapped)

        # Require at least one high-value night/crossing class (`traffic_light`, `truck`, `bus`, `bicycle`, `motorcycle`).
        focus = mapped_set & {"traffic_light", "truck", "bus", "bicycle", "motorcycle"}
        if not focus:
            continue

        score = (
            (4 if "truck" in focus else 0)
            + (4 if "traffic_light" in focus else 0)
            + (3 if "bus" in focus else 0)
            + (2 if ("bicycle" in focus or "motorcycle" in focus) else 0)
            + (3 if is_night else 1)
            + (2 if is_adverse else 0)
        )
        candidates.append((score, hed.deterministic_hash_float(f"ext3_bdd:{rel_path}"), sample))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = [item[2] for item in candidates[:max_samples]]
    print(f"Selected {len(chosen)} unseen night/adverse BDD100K street frames", flush=True)

    # Boost `traffic_light`, `truck`, and `bus` portrait anchor priority during EXT3_BDD cropping
    orig_priority = dict(hed.PORTRAIT_ANCHOR_PRIORITY)
    hed.PORTRAIT_ANCHOR_PRIORITY.update({"truck": 105, "traffic_light": 104, "bus": 102})
    try:
        def _fetch(sample: dict) -> int:
            rel_path = sample["filepath"]
            stem_id = Path(rel_path).stem
            raw = hed.fetch_bytes(f"https://huggingface.co/datasets/dgural/bdd100k/resolve/main/{rel_path}", timeout=25)
            if not raw:
                return 0
            meta = sample.get("metadata") or {}
            img = hed.decode_image_matching_dims(raw, meta.get("width"), meta.get("height"))
            if img is None:
                return 0
            h, w = img.shape[:2]
            boxes: list[tuple[int | None, float, float, float, float]] = []
            for d in ((sample.get("detections") or {}).get("detections")) or []:
                bb = d.get("bounding_box")
                if not bb or len(bb) != 4:
                    continue
                x1, y1 = float(bb[0]) * w, float(bb[1]) * h
                x2, y2 = (float(bb[0]) + float(bb[2])) * w, (float(bb[1]) + float(bb[3])) * h
                lbl = (d.get("label") or "").lower().strip()
                if lbl not in hed.BDD_LABEL_MAP:
                    boxes.append((None, x1, y1, x2, y2))
                else:
                    target = hed.BDD_LABEL_MAP[lbl]
                    boxes.append((CLASS_TO_ID[target] if target else None, x1, y1, x2, y2))
            return hed.write_sample(dataset_dir, img, boxes, "train", f"EXT3_BDD_{stem_id}", make_portrait=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            written = sum(pool.map(_fetch, chosen))
    finally:
        hed.PORTRAIT_ANCHOR_PRIORITY.clear()
        hed.PORTRAIT_ANCHOR_PRIORITY.update(orig_priority)

    for sample in chosen:
        seen_bdd.add(Path(sample["filepath"]).stem)
    marker.write_text(json.dumps({"train": written, "source_frames": len(chosen)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT3_BDD night/rain boost: train={written}", flush=True)
    return written


def harvest_v3_coco_indoor_and_weak(
    dataset_dir: Path,
    work_dir: Path,
    seen_coco: set[str],
    max_images: int = 1500,
    workers: int = 28,
) -> int:
    marker = dataset_dir / ".ext3_coco_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT3_COCO indoor anti-hallucination & weak-class boost already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [2/3] Harvesting Unseen COCO Indoor Non-Plant Clutter & Weak Classes (EXT3_COCO_*) ===", flush=True)
    ann_zip = hed.download_file(
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        work_dir / "annotations_trainval2017.zip",
        timeout=300,
    )
    ann_dir = work_dir / "annotations"
    if not (ann_dir / "instances_train2017.json").exists():
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_train2017.json", work_dir)

    payload = json.loads((ann_dir / "instances_train2017.json").read_text(encoding="utf-8"))
    cat_id_to_target = {
        int(cat["id"]): hed.COCO_NAME_TO_CLASS.get(cat["name"].lower().strip())
        for cat in payload.get("categories", [])
    }
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    images = [
        img for img in payload.get("images", [])
        if int(img["id"]) in anns_by_img and img["file_name"].rsplit(".", 1)[0] not in seen_coco
    ]
    images.sort(key=lambda info: hed.deterministic_hash_float(f"ext3_coco:{info['file_name']}"))

    tracker: Counter = Counter()
    selected: list[tuple[dict, list[tuple[int | None, float, float, float, float]]]] = []

    for info in images:
        boxes: list[tuple[int | None, float, float, float, float]] = []
        raw_cats: set[int] = set()
        present_targets: set[str] = set()

        for ann in anns_by_img[int(info["id"])]:
            bb = ann.get("bbox")
            if not bb or len(bb) != 4 or bb[2] <= 0 or bb[3] <= 0:
                continue
            cat_id = int(ann["category_id"])
            raw_cats.add(cat_id)
            x1, y1, bw, bh = (float(v) for v in bb)
            target = cat_id_to_target.get(cat_id)
            if target is None or int(ann.get("iscrowd", 0)) == 1:
                boxes.append((None, x1, y1, x1 + bw, y1 + bh))
            else:
                boxes.append((CLASS_TO_ID[target], x1, y1, x1 + bw, y1 + bh))
                present_targets.add(target)

        if not present_targets:
            continue

        # Never add more `potted_plant` positives in v3 — v2 over-predicted `potted_plant` indoors (147 FP)!
        if COCO_POTTED_PLANT_CAT_ID in raw_cats:
            continue

        wanted: set[str] = set()
        if (raw_cats & COCO_INDOOR_CLUTTER_CAT_IDS) and (
            present_targets & {"chair", "table", "carrier", "person", "dog"}
        ):
            if tracker["indoor_no_plant"] < V3_COCO_QUOTAS["indoor_no_plant"]:
                wanted.add("indoor_no_plant")

        for cls_key, quota in V3_COCO_QUOTAS.items():
            if cls_key != "indoor_no_plant" and cls_key in present_targets and tracker[cls_key] < quota:
                wanted.add(cls_key)

        if not wanted:
            continue

        selected.append((info, boxes))
        for k in wanted:
            tracker[k] += 1
        if len(selected) >= max_images or all(tracker[k] >= q for k, q in V3_COCO_QUOTAS.items()):
            break

    print(f"Selected {len(selected)} unseen COCO train2017 frames | quotas={dict(tracker)}", flush=True)

    def _fetch(job: tuple[dict, list]) -> int:
        info, boxes = job
        fname = info["file_name"]
        raw = hed.fetch_bytes(f"http://images.cocodataset.org/train2017/{fname}", timeout=20)
        if not raw:
            return 0
        img = hed.decode_image_matching_dims(raw, info.get("width"), info.get("height"))
        if img is None:
            return 0
        stem_id = fname.rsplit(".", 1)[0]
        return hed.write_sample(dataset_dir, img, boxes, "train", f"EXT3_COCO_{stem_id}", make_portrait=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        written = sum(pool.map(_fetch, selected))

    for info, _ in selected:
        seen_coco.add(info["file_name"].rsplit(".", 1)[0])
    marker.write_text(json.dumps({"train": written, "quotas": dict(tracker)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT3_COCO indoor anti-hallucination & weak boost: train={written}", flush=True)
    return written


def _stream_unseen_v3_oid(
    csv_url: str,
    oid_s3_split: str,
    seen_oid: set[str],
    quotas: dict[str, int],
    tracker: Counter,
    max_total_images: int,
) -> list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]]:
    selected: list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]] = []
    focus_set = set(quotas.keys())
    req = urllib.request.Request(csv_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
        reader = csv.reader(text_stream)
        header = next(reader, None)
        if not header:
            return selected
        col = {name: i for i, name in enumerate(header)}
        idx_id, idx_mid = col["ImageID"], col["LabelName"]
        idx_xmin, idx_xmax = col["XMin"], col["XMax"]
        idx_ymin, idx_ymax = col["YMin"], col["YMax"]
        idx_grp = col.get("IsGroupOf", -1)
        idx_dep = col.get("IsDepiction", -1)

        for image_id, group_iter in itertools.groupby(reader, key=lambda r: r[idx_id]):
            if image_id in seen_oid:
                continue
            rows = list(group_iter)
            has_depiction_focus = False
            has_plant = False
            wanted: set[str] = set()
            norm_boxes: list[tuple[int | None, float, float, float, float]] = []

            for r in rows:
                mid = r[idx_mid]
                is_grp = idx_grp >= 0 and r[idx_grp] == "1"
                is_dep = idx_dep >= 0 and r[idx_dep] == "1"
                xmin, xmax = float(r[idx_xmin]), float(r[idx_xmax])
                ymin, ymax = float(r[idx_ymin]), float(r[idx_ymax])
                if xmax <= xmin or ymax <= ymin:
                    continue
                target = hed.OID_MID_TO_CLASS.get(mid)
                if target == "potted_plant":
                    has_plant = True
                if target is None:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_dep:
                    if target in focus_set:
                        has_depiction_focus = True
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_grp:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                norm_boxes.append((CLASS_TO_ID[target], xmin, ymin, xmax, ymax))
                if target in quotas and tracker[target] < quotas[target]:
                    wanted.add(target)

            if has_depiction_focus or has_plant or not wanted:
                continue
            seen_oid.add(image_id)
            selected.append((oid_s3_split, image_id, norm_boxes))
            for c in wanted:
                tracker[c] += 1
            if len(selected) >= max_total_images or all(tracker[c] >= q for c, q in quotas.items()):
                break
    return selected


def harvest_v3_oid_bins_and_furniture(
    dataset_dir: Path,
    seen_oid: set[str],
    max_images: int = 1150,
    workers: int = 28,
) -> int:
    marker = dataset_dir / ".ext3_oid_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT3_OID indoor/portrait bins & furniture already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [3/3] Harvesting Unseen Open Images Wastebaskets, Furniture, Trucks & Signals (EXT3_OID_*) ===", flush=True)
    tracker: Counter = Counter()
    items = _stream_unseen_v3_oid(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        "test",
        seen_oid,
        V3_OID_QUOTAS,
        tracker,
        max_total_images=min(450, max_images),
    )
    if len(items) < max_images and not all(tracker[c] >= q for c, q in V3_OID_QUOTAS.items()):
        items.extend(
            _stream_unseen_v3_oid(
                "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
                "train",
                seen_oid,
                V3_OID_QUOTAS,
                tracker,
                max_total_images=max_images - len(items),
            )
        )
    print(f"Selected {len(items)} unseen Open Images frames | quotas={dict(tracker)}", flush=True)

    def _fetch(job: tuple[str, str, list]) -> int:
        s3_split, img_id, nboxes = job
        raw = hed.fetch_bytes(f"https://open-images-dataset.s3.amazonaws.com/{s3_split}/{img_id}.jpg", timeout=20)
        if not raw:
            return 0
        img = hed.decode_image_matching_dims(raw)
        if img is None:
            return 0
        h, w = img.shape[:2]
        pboxes = [(cid, x1 * w, y1 * h, x2 * w, y2 * h) for cid, x1, y1, x2, y2 in nboxes]
        return hed.write_sample(dataset_dir, img, pboxes, "train", f"EXT3_OID_{img_id}", make_portrait=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        written = sum(pool.map(_fetch, items))

    marker.write_text(json.dumps({"train": written, "quotas": dict(tracker)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT3_OID bins & furniture boost: train={written}", flush=True)
    return written


def save_v3_delta_tar(dataset_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name(tar_path.name + ".partial")
    added = 0
    with tarfile.open(partial, "w") as tf:
        for kind in ("images", "labels", "ignore"):
            folder = dataset_dir / kind / "train"
            if not folder.exists():
                continue
            for path in sorted(folder.glob("EXT3_*")):
                tf.add(path, arcname=f"{dataset_dir.name}/{kind}/train/{path.name}")
                added += 1
        for marker in sorted(dataset_dir.glob(".ext3_*_done.json")):
            tf.add(marker, arcname=f"{dataset_dir.name}/{marker.name}")
    partial.replace(tar_path)
    print(f"[CACHED] Saved {added} EXT3_* files ({tar_path.stat().st_size / (1024**3):.2f} GiB) -> {tar_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harvest targeted v3 night & indoor anti-hallucination delta (EXT3_*).")
    parser.add_argument("--output", type=Path, default=Path("datasets/colab_finetune"), help="Target YOLO dataset root.")
    parser.add_argument("--work", type=Path, default=Path("/content/ext3_harvest_work"), help="Scratch download dir.")
    parser.add_argument("--cache-tar", type=Path, default=None, help="Optional Google Drive delta .tar cache path.")
    parser.add_argument("--workers", type=int, default=28, help="HTTP download worker threads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hed.ensure_split_dirs(args.output)

    if args.cache_tar and args.cache_tar.exists():
        if not any((args.output / "images" / "train").glob("EXT3_*.jpg")):
            print(f"Restoring cached v3 night/indoor delta tar {args.cache_tar} -> {args.output.parent} ...", flush=True)
            with tarfile.open(args.cache_tar, "r") as tf:
                tf.extractall(args.output.parent)
            print("Restored v3 night/indoor delta from cache!", flush=True)
            return

    args.work.mkdir(parents=True, exist_ok=True)
    seen = collect_existing_v3_source_ids(args.output)
    print(
        f"Existing source IDs excluded from v3 harvesting: bdd={len(seen['bdd'])}, "
        f"coco={len(seen['coco'])}, oid={len(seen['oid'])}",
        flush=True,
    )

    stats = {
        "bdd_night": harvest_v3_night_bdd(args.output, args.work, seen["bdd"], workers=min(24, args.workers)),
        "coco_indoor_weak": harvest_v3_coco_indoor_and_weak(args.output, args.work, seen["coco"], workers=args.workers),
        "oid_bins_weak": harvest_v3_oid_bins_and_furniture(args.output, seen["oid"], workers=args.workers),
    }
    print(f"\n=== V3 Night & Indoor Delta Harvest Summary: {stats} (total new train samples={sum(stats.values())}) ===", flush=True)
    shutil.rmtree(args.work, ignore_errors=True)
    if args.cache_tar:
        save_v3_delta_tar(args.output, args.cache_tar)


if __name__ == "__main__":
    main()
