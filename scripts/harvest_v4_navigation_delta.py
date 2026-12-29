"""Harvest v4 Navigation Landmarks & Structural Safety Delta (`EXT4_*`): `crosswalk`, `door`, `stairs`.

Expands Gilnun's 31-class obstacle detector into a 34-class navigation & obstacle detector so blind
and low-vision users get last-10-meter destination & crossing guidance on EVERY iPhone (including
non-LiDAR models):
  - Class 31: `crosswalk` (`횡단보도`) — zebra stripes / pedestrian road crossings (day, night, rain, glare)
  - Class 32: `door` (`출입문`)       — building, storefront, glass, and room entrance doors
  - Class 33: `stairs` (`계단`)       — ascending & descending staircases (indoor & outdoor)

Sources (100% public, open-licensed, zero overlap with existing `EXT_*` / `EXTW_*` / `EXT3_*` splits):
1. `EXT4_ROD_*` — `Abtinzandi/Obstacle-Detection-Dataset-YOLO` (MIT License): smartphone assistive-vision
                  frames containing `Stairs` (1,687 boxes) and `Pedestrian crosswalk` (2,493 boxes) plus
                  exhaustive multi-class street obstacle annotations (`person`, `car`, `pole`, `trash_bin`,
                  `barricade`, `traffic_cone`, `bench`, `chair`, `dog`, etc.).
2. `EXT4_CDS_*` — `zzd0225/crosswalk-detection-dataset` (`CDSet-3434`, Apache-2.0): 3,434 street-level
                  day, night, rainy, occluded, and glare crosswalk scenes (`0: crosswalk`; `1: guide_arrows`
                  kept as negative road-paint background so turn arrows are never mistaken for crosswalks).
3. `EXT4_OID_*` — Google Open Images V6/V7 (CC-BY 4.0): unseen consumer photos of real walkable `Door`
                  (`/m/02dgv`) and `Stairs` (`/m/01lynh`) alongside co-occurring street/indoor objects.

Writes `train` (+ target-centered `9:16` `*_PRT.jpg` portrait crops), `val` (+ `*_PRT.jpg`), and a
dedicated 5th held-out evaluation benchmark `nav_test` (`9:16` upright portrait at `1280px`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import itertools
import json
from pathlib import Path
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


CLASS_34_TO_ID: dict[str, int] = dict(pcf.ALL_34_CLASS_TO_ID)

# ROD 25-class mapping:
# - `"SKIP"`: holistic scene regions (`Building`, `Road`) that enclose doors/stairs/crosswalks and must NOT enter `ignore/`.
# - `None`: discrete unmapped objects (`Manhole`, `Teraffic Barrel`, `Bicycle Rack`) placed in `ignore/`.
ROD_ID_TO_TARGET: dict[int, str | None] = {
    0: "bicycle",           # Bike
    1: "SKIP",              # Building (encloses doors/signs/stairs)
    2: "car",               # Car
    3: "person",            # Person
    4: "stairs",            # Stairs -> class 33
    5: "traffic_sign",      # Traffic sign
    6: "pole",              # Electrical Pole
    7: "SKIP",              # Road (encloses crosswalks/vehicles)
    8: "motorcycle",        # Motorcycle
    9: "trash_bin",         # Dustbin
    10: "dog",              # Dog
    11: None,               # Manhole -> ignore/
    12: "tree_trunk",       # Tree
    13: "barricade",        # Guard rail
    14: "crosswalk",        # Pedestrian crosswalk -> class 31
    15: "truck",            # Truck
    16: "bus",              # Bus
    17: "bench",            # Bench
    18: "traffic_cone",     # Traffic Cone
    19: "fire_hydrant",     # Fire hydrant
    20: None,               # Teraffic Barrel -> ignore/
    21: "potted_plant",     # Plant Pot
    22: "power_controller", # Electrical Box
    23: "chair",            # Chair
    24: None,               # Bicycle Rack -> ignore/
}

ROD_NAV_SOURCE_IDS: set[int] = {4, 14}  # Stairs, Pedestrian crosswalk

OID_V4_MID_TO_CLASS: dict[str, str] = {
    **hed.OID_MID_TO_CLASS,
    "/m/02dgv": "door",     # Door -> class 32
    "/m/01lynh": "stairs",  # Stairs -> class 33
}

# Structural containers or sub-parts that overlap doors/stairs/people and must not enter `ignore/`.
OID_V4_CONTAINER_SKIP_MIDS: set[str] = {
    "/m/03c7gz",  # Door handle (inside Door)
    "/m/0d4v4",   # Window
    "/m/0cgh4",   # Building
    "/m/03jm5",   # House
    "/m/07yv9",   # Vehicle (generic super-category)
    "/m/02p0tk3", # Human body
    "/m/0dzct",   # Human face
    "/m/04hgtk",  # Human head
    "/m/0k65p",   # Human hand
    "/m/035r7c",  # Human leg
    "/m/0176mf",  # Belt / clothing subparts
    "/m/09j2d",   # Clothing
}

V4_OID_TRAIN_QUOTAS: dict[str, int] = {
    "door": 2000,
    "stairs": 950,
}

V4_OID_VAL_QUOTAS: dict[str, int] = {
    "door": 220,
    "stairs": 180,
}


def collect_existing_oid_ids(dataset_dir: Path) -> set[str]:
    """Collect every Open Images `ImageID` across all splits (`train`, `val`, `ext_test`, `nav_test`)."""

    seen: set[str] = set()
    images_root = dataset_dir / "images"
    if not images_root.exists():
        return seen

    prefixes = ("EXT_OID_", "EXTW_OID_", "EXT3_OID_", "EXT4_OID_")
    for split_dir in images_root.iterdir():
        if not split_dir.is_dir():
            continue
        for p in split_dir.glob("*.jpg"):
            stem = p.stem
            base = stem[:-4] if stem.endswith("_PRT") else stem
            for pfx in prefixes:
                if base.startswith(pfx):
                    seen.add(base[len(pfx) :])
    return seen


def map_rod_yolo_boxes(
    bboxes_yolo: list[dict],
    width: int,
    height: int,
) -> tuple[list[tuple[int | None, float, float, float, float]], set[str]]:
    """Convert ROD `metadata.csv` `bboxes_yolo` entries into pixel `(cid | None, x1, y1, x2, y2)` tuples."""

    mapped_boxes: list[tuple[int | None, float, float, float, float]] = []
    present_nav: set[str] = set()
    for item in bboxes_yolo:
        try:
            src_cid = int(item["class_id"])
            cx = float(item["x_center"])
            cy = float(item["y_center"])
            bw = float(item["width"])
            bh = float(item["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if bw <= 0 or bh <= 0:
            continue
        target = ROD_ID_TO_TARGET.get(src_cid)
        if target == "SKIP":
            continue
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        if target is None:
            mapped_boxes.append((None, x1, y1, x2, y2))
        else:
            mapped_boxes.append((CLASS_34_TO_ID[target], x1, y1, x2, y2))
            if target in {"crosswalk", "stairs"} and (bw * bh) >= 0.004:
                present_nav.add(target)
    return mapped_boxes, present_nav


def _select_rod_rows(csv_path: Path, src_split: str, max_keep: int) -> list[tuple[str, list[dict]]]:
    candidates: list[tuple[int, float, str, list[dict]]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            rel_img = (row.get("file_name") or "").strip()
            raw_json = (row.get("bboxes_yolo") or "").strip()
            if not rel_img or not raw_json:
                continue
            raw_cids = {
                int(tok)
                for tok in (row.get("class_ids") or "").replace(";", ",").split(",")
                if tok.strip().isdigit()
            }
            if not (raw_cids & ROD_NAV_SOURCE_IDS):
                continue
            try:
                bboxes = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            has_stairs = any(int(b.get("class_id", -1)) == 4 and float(b.get("width", 0)) * float(b.get("height", 0)) >= 0.004 for b in bboxes)
            has_cwalk = any(int(b.get("class_id", -1)) == 14 and float(b.get("width", 0)) * float(b.get("height", 0)) >= 0.004 for b in bboxes)
            if not (has_stairs or has_cwalk):
                continue
            # Prioritize frames with `stairs` (rarer than crosswalk) or both together.
            priority = (3 if has_stairs else 0) + (2 if has_cwalk else 0)
            candidates.append((priority, hed.deterministic_hash_float(f"ext4_rod:{src_split}:{rel_img}"), rel_img, bboxes))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [(rel_img, bboxes) for _p, _h, rel_img, bboxes in candidates[:max_keep]]


def harvest_v4_rod_crosswalk_stairs(
    dataset_dir: Path,
    work_dir: Path,
    max_train: int = 2600,
    max_val: int = 450,
    max_test: int = 300,
    workers: int = 28,
) -> dict[str, int]:
    marker = dataset_dir / ".ext4_rod_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT4_ROD crosswalk & stairs already harvested: {stats}", flush=True)
        return stats

    print("\n=== [1/3] Harvesting ROD Assistive-Vision Crosswalk & Stairs (EXT4_ROD_*) ===", flush=True)
    base_url = "https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO/resolve/main"
    split_specs = [
        ("train", "train", max_train),
        ("valid", "val", max_val),
        ("test", "nav_test", max_test),
    ]

    jobs: list[tuple[str, str, str, list[dict]]] = []
    for src_split, dst_split, cap in split_specs:
        meta_csv = hed.download_file(
            f"{base_url}/{src_split}/metadata.csv",
            work_dir / f"rod_{src_split}_metadata.csv",
            timeout=120,
        )
        picked = _select_rod_rows(meta_csv, src_split, cap)
        print(f"  ROD {src_split} -> {dst_split}: selected {len(picked)} crosswalk/stairs frames", flush=True)
        for rel_img, bboxes in picked:
            jobs.append((src_split, dst_split, rel_img, bboxes))

    def _fetch_rod(job: tuple[str, str, str, list[dict]]) -> tuple[str, int]:
        src_split, dst_split, rel_img, bboxes = job
        raw = hed.fetch_bytes(f"{base_url}/{src_split}/{rel_img}", timeout=25)
        if not raw:
            return dst_split, 0
        img = hed.decode_image_matching_dims(raw)
        if img is None:
            return dst_split, 0
        h, w = img.shape[:2]
        pixel_boxes, present_nav = map_rod_yolo_boxes(bboxes, w, h)
        if not present_nav:
            return dst_split, 0
        clean_stem = Path(rel_img).stem
        out_stem = f"EXT4_ROD_{src_split[:2]}_{clean_stem}"
        make_prt = dst_split != "nav_test" and (hed.deterministic_hash_float(f"rod_prt:{out_stem}") < 0.65)
        return dst_split, hed.write_sample(dataset_dir, img, pixel_boxes, dst_split, out_stem, make_portrait=make_prt)

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_rod, jobs):
            counts[sp] += cnt

    stats = {k: int(counts[k]) for k in ("train", "val", "nav_test")}
    marker.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT4_ROD crosswalk & stairs: {stats}", flush=True)
    return stats


def parse_cdset_yolo_lines(
    raw_lines: list[str],
    width: int,
    height: int,
) -> list[tuple[int | None, float, float, float, float]]:
    """Map CDSet-3434 YOLO lines (`0: crosswalk`, `1: guide_arrows` -> skipped)."""

    crosswalk_cid = CLASS_34_TO_ID["crosswalk"]
    boxes: list[tuple[int | None, float, float, float, float]] = []
    for line in raw_lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            src_cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if src_cid != 0 or bw <= 0 or bh <= 0 or (bw * bh) < 0.004:
            continue
        boxes.append((
            crosswalk_cid,
            (cx - bw / 2.0) * width,
            (cy - bh / 2.0) * height,
            (cx + bw / 2.0) * width,
            (cy + bh / 2.0) * height,
        ))
    return boxes


def harvest_v4_cdset_crosswalk(
    dataset_dir: Path,
    work_dir: Path,
    max_train: int = 1750,
    max_val: int = 200,
    max_nav_test: int = 180,
) -> dict[str, int]:
    marker = dataset_dir / ".ext4_cdset_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT4_CDS crosswalks already harvested: {stats}", flush=True)
        return stats

    print("\n=== [2/3] Harvesting CDSet-3434 Day/Night/Rain/Glare Crosswalks (EXT4_CDS_*) ===", flush=True)
    cdset_zip = hed.download_file(
        "https://huggingface.co/datasets/zzd0225/crosswalk-detection-dataset/resolve/main/CDSet.zip",
        work_dir / "CDSet.zip",
        timeout=600,
    )

    counts: Counter = Counter()
    try:
        with zipfile.ZipFile(cdset_zip, "r") as zf:
            names_set = set(zf.namelist())
            train_lbls = sorted(
                [n for n in names_set if "dataset_YOLO_format_3434/labels/train/" in n and n.endswith(".txt")],
                key=lambda n: hed.deterministic_hash_float(f"cds_tr:{n}"),
            )
            test_lbls = sorted(
                [n for n in names_set if "dataset_YOLO_format_3434/labels/test/" in n and n.endswith(".txt")],
                key=lambda n: hed.deterministic_hash_float(f"cds_te:{n}"),
            )

            def _process_entry(lbl_entry: str, dst_split: str) -> int:
                raw_txt = zf.read(lbl_entry).decode("utf-8", errors="replace").splitlines()
                img_base = lbl_entry.replace("/labels/", "/images/")[:-4]
                img_entry = next((img_base + ext for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG") if img_base + ext in names_set), None)
                if img_entry is None:
                    return 0
                img = hed.decode_image_matching_dims(zf.read(img_entry))
                if img is None:
                    return 0
                h, w = img.shape[:2]
                boxes = parse_cdset_yolo_lines(raw_txt, w, h)
                if not boxes:
                    return 0
                clean_stem = Path(lbl_entry).stem
                out_stem = f"EXT4_CDS_{clean_stem}"
                make_prt = dst_split != "nav_test" and (hed.deterministic_hash_float(f"cds_prt:{clean_stem}") < 0.70)
                return hed.write_sample(dataset_dir, img, boxes, dst_split, out_stem, make_portrait=make_prt)

            kept_test = 0
            for entry in test_lbls:
                if kept_test >= max_nav_test:
                    break
                wrote = _process_entry(entry, "nav_test")
                if wrote > 0:
                    counts["nav_test"] += wrote
                    kept_test += 1

            kept_val = 0
            kept_train = 0
            for entry in train_lbls:
                if kept_val < max_val:
                    wrote = _process_entry(entry, "val")
                    if wrote > 0:
                        counts["val"] += wrote
                        kept_val += 1
                elif kept_train < max_train:
                    wrote = _process_entry(entry, "train")
                    if wrote > 0:
                        counts["train"] += wrote
                        kept_train += 1
                else:
                    break
    finally:
        cdset_zip.unlink(missing_ok=True)

    stats = {k: int(counts[k]) for k in ("train", "val", "nav_test")}
    marker.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT4_CDS crosswalks: {stats}", flush=True)
    return stats


def _stream_oid_v4_doors_stairs(
    csv_url: str,
    oid_s3_split: str,
    quotas: dict[str, int],
    tracker: Counter,
    seen_oid: set[str],
    max_total_images: int,
) -> list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]]:
    selected: list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]] = []
    req = urllib.request.Request(csv_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
        reader = csv.reader(text_stream)
        header = next(reader, None)
        if not header:
            return selected
        col = {name: i for i, name in enumerate(header)}
        idx_id = col["ImageID"]
        idx_mid = col["LabelName"]
        idx_xmin, idx_xmax = col["XMin"], col["XMax"]
        idx_ymin, idx_ymax = col["YMin"], col["YMax"]
        idx_grp = col.get("IsGroupOf", -1)
        idx_dep = col.get("IsDepiction", -1)

        for image_id, group_iter in itertools.groupby(reader, key=lambda r: r[idx_id]):
            if image_id in seen_oid:
                continue
            rows = list(group_iter)
            has_depiction_focus = False
            wanted: set[str] = set()
            norm_boxes: list[tuple[int | None, float, float, float, float]] = []

            for r in rows:
                mid = r[idx_mid]
                if mid in OID_V4_CONTAINER_SKIP_MIDS:
                    continue
                is_grp = idx_grp >= 0 and r[idx_grp] == "1"
                is_dep = idx_dep >= 0 and r[idx_dep] == "1"
                xmin, xmax = float(r[idx_xmin]), float(r[idx_xmax])
                ymin, ymax = float(r[idx_ymin]), float(r[idx_ymax])
                if xmax <= xmin or ymax <= ymin:
                    continue
                rel_area = (xmax - xmin) * (ymax - ymin)
                target = OID_V4_MID_TO_CLASS.get(mid)
                if target is None:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_dep:
                    if target in quotas:
                        has_depiction_focus = True
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_grp:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue

                if target in {"door", "stairs"} and rel_area < 0.012:
                    # Tiny distant dollhouse/background doors < 1.2% of frame go to ignore/.
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue

                norm_boxes.append((CLASS_34_TO_ID[target], xmin, ymin, xmax, ymax))
                if target in quotas and tracker[target] < quotas[target]:
                    wanted.add(target)

            if has_depiction_focus or not wanted:
                continue

            selected.append((oid_s3_split, image_id, norm_boxes))
            seen_oid.add(image_id)
            for c in wanted:
                tracker[c] += 1
            if len(selected) >= max_total_images or all(tracker[c] >= q for c, q in quotas.items()):
                break
    return selected


def harvest_v4_oid_doors_and_stairs(
    dataset_dir: Path,
    seen_oid: set[str],
    workers: int = 32,
) -> dict[str, int]:
    marker = dataset_dir / ".ext4_oid_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXT4_OID doors & stairs already harvested: {stats}", flush=True)
        return stats

    print("\n=== [3/3] Harvesting Unseen Open Images V6/V7 Doors & Stairs (EXT4_OID_*) ===", flush=True)
    val_tracker: Counter = Counter()
    val_pool = _stream_oid_v4_doors_stairs(
        "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
        "validation",
        V4_OID_VAL_QUOTAS,
        val_tracker,
        seen_oid,
        max_total_images=400,
    )

    train_tracker: Counter = Counter()
    train_pool = _stream_oid_v4_doors_stairs(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        "test",
        V4_OID_TRAIN_QUOTAS,
        train_tracker,
        seen_oid,
        max_total_images=1200,
    )
    if not all(train_tracker[c] >= q for c, q in V4_OID_TRAIN_QUOTAS.items()):
        train_pool.extend(
            _stream_oid_v4_doors_stairs(
                "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
                "train",
                V4_OID_TRAIN_QUOTAS,
                train_tracker,
                seen_oid,
                max_total_images=2950 - len(train_pool),
            )
        )
    print(f"  Selected EXT4_OID frames: val_pool={len(val_pool)}, train_pool={len(train_pool)} | train_quotas={dict(train_tracker)}", flush=True)

    jobs: list[tuple[str, str, str, list[tuple[int | None, float, float, float, float]]]] = []
    for idx, (s3_split, img_id, nboxes) in enumerate(val_pool):
        dst_split = "nav_test" if idx < min(180, max(60, len(val_pool) // 2)) else "val"
        jobs.append((dst_split, s3_split, img_id, nboxes))
    for s3_split, img_id, nboxes in train_pool:
        jobs.append(("train", s3_split, img_id, nboxes))

    def _fetch_oid_v4(job: tuple[str, str, str, list]) -> tuple[str, int]:
        dst_split, s3_split, img_id, nboxes = job
        raw = hed.fetch_bytes(f"https://open-images-dataset.s3.amazonaws.com/{s3_split}/{img_id}.jpg", timeout=22)
        if not raw:
            return dst_split, 0
        img = hed.decode_image_matching_dims(raw)
        if img is None:
            return dst_split, 0
        h, w = img.shape[:2]
        pboxes = [(cid, x1 * w, y1 * h, x2 * w, y2 * h) for cid, x1, y1, x2, y2 in nboxes]
        out_stem = f"EXT4_OID_{img_id}"
        make_prt = dst_split != "nav_test" and (hed.deterministic_hash_float(f"oid4_prt:{img_id}") < 0.65)
        return dst_split, hed.write_sample(dataset_dir, img, pboxes, dst_split, out_stem, make_portrait=make_prt)

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_oid_v4, jobs):
            counts[sp] += cnt

    stats = {k: int(counts[k]) for k in ("train", "val", "nav_test")}
    marker.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXT4_OID doors & stairs: {stats}", flush=True)
    return stats


def save_v4_delta_tar(dataset_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name(tar_path.name + ".partial")
    added = 0
    print(f"\nArchiving EXT4_* navigation delta -> {tar_path} ...", flush=True)
    with tarfile.open(partial, "w") as tar:
        for kind in ("images", "labels", "ignore"):
            for sp in ("train", "val", "nav_test"):
                folder = dataset_dir / kind / sp
                if not folder.exists():
                    continue
                for p in sorted(folder.glob("EXT4_*")):
                    tar.add(p, arcname=f"{dataset_dir.name}/{kind}/{sp}/{p.name}")
                    added += 1
        for marker in sorted(dataset_dir.glob(".ext4_*_done.json")):
            tar.add(marker, arcname=f"{dataset_dir.name}/{marker.name}")
    partial.replace(tar_path)
    print(f"Saved EXT4_* delta archive ({added} files, {tar_path.stat().st_size / (1024**2):.1f} MiB) -> {tar_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harvest v4 crosswalk, door, and stairs datasets (EXT4_*).")
    parser.add_argument("--output", type=Path, default=Path("datasets/colab_finetune"), help="Dataset directory.")
    parser.add_argument("--work", type=Path, default=Path("/tmp/ext4_harvest_work"), help="Temporary download dir.")
    parser.add_argument("--cache-tar", type=Path, default=None, help="Optional Google Drive delta .tar output path.")
    parser.add_argument("--workers", type=int, default=28, help="Parallel download threads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.output.resolve()
    work_dir = args.work.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    for sp in ("train", "val", "nav_test"):
        for kind in ("images", "labels", "ignore"):
            (dataset_dir / kind / sp).mkdir(parents=True, exist_ok=True)

    orig_class_map = dict(hed.CLASS_TO_ID)
    hed.CLASS_TO_ID.update(CLASS_34_TO_ID)
    try:
        seen_oid = collect_existing_oid_ids(dataset_dir)
        print(f"Existing Open Images IDs excluded for zero-leakage harvesting: {len(seen_oid)}", flush=True)
        s_rod = harvest_v4_rod_crosswalk_stairs(dataset_dir, work_dir, workers=args.workers)
        s_cds = harvest_v4_cdset_crosswalk(dataset_dir, work_dir)
        s_oid = harvest_v4_oid_doors_and_stairs(dataset_dir, seen_oid, workers=args.workers)
        print(f"\n=== EXT4 Navigation Delta Summary ===\n  ROD:   {s_rod}\n  CDSet: {s_cds}\n  OID:   {s_oid}", flush=True)
    finally:
        hed.CLASS_TO_ID.clear()
        hed.CLASS_TO_ID.update(orig_class_map)

    if args.cache_tar:
        save_v4_delta_tar(dataset_dir, args.cache_tar.resolve())


if __name__ == "__main__":
    main()
