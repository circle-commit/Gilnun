"""Harvest targeted non-overlapping weak-class training samples (`EXTW_*`) for YOLO26m v2.

Targets the 5 classes identified by 4-suite slice analysis on `yolo26m_31c_v1`:
1. `traffic_cone` & `barricade`: Scans remaining unseen frames in `Aryan006/cone-distance-v1`
   (`train_000.tar`, `train_001.tar`), skipping every stem already in `EXT_AVN_*` across all splits,
   and saves 100% 9:16 portrait-anchored views (`EXTW_AVN_*` + `EXTW_AVN_*_PRT`).
2. `trash` (portrait street litter): Generates missing 9:16 portrait crops (`EXTW_TACO_*_PRT`)
   centered on litter boxes for existing landscape `EXT_TACO_*` training images.
3. `potted_plant` (indoor/hallway plants), `bench`, `carrier`, `chair`, `fire_hydrant`, `parking_meter`:
   Harvests unseen `COCO train2017` frames (`EXTW_COCO_*`), strictly disjoint from `EXT_COCO_*` and `NEG_COCO_*`.
4. `scooter`, `potted_plant` (`Houseplant` + `Flowerpot`), `trash` (`Plastic bag` `/m/05gqfk`),
   `trash_bin`, `wheelchair`: Harvests unseen `Open Images V6/V7` frames (`EXTW_OID_*`), strictly
   disjoint from `EXT_OID_*`.

Zero test/val leakage: only writes into `train` and checks all existing `train`/`val`/`ext_test`/`indoor_test`
filenames before accepting any candidate image ID.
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

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_external_datasets as hed  # noqa: E402
import prepare_colab_finetune as pcf  # noqa: E402


CLASS_TO_ID = dict(pcf.CLASS_TO_ID)

WEAK_COCO_QUOTAS: dict[str, int] = {
    "potted_plant": 750,
    "chair": 240,
    "bench": 220,
    "carrier": 220,
    "fire_hydrant": 140,
    "parking_meter": 120,
}

# Extend verified Open Images MIDs with `/m/05gqfk` (`Plastic bag` -> `trash`).
WEAK_OID_MID_TO_CLASS: dict[str, str] = {
    **hed.OID_MID_TO_CLASS,
    "/m/05gqfk": "trash",
}

WEAK_OID_QUOTAS: dict[str, int] = {
    "potted_plant": 500,
    "scooter": 350,
    "trash_bin": 280,
    "trash": 260,
    "wheelchair": 220,
    "carrier": 180,
}


def collect_existing_source_ids(dataset_dir: Path) -> dict[str, set[str]]:
    """Collect all source IDs already present across every split to guarantee zero overlap/leakage."""

    seen: dict[str, set[str]] = {"avn": set(), "coco": set(), "oid": set(), "taco_prt": set()}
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
                ("EXT_AVN_", "avn"),
                ("EXTW_AVN_", "avn"),
                ("EXT_COCO_", "coco"),
                ("EXTW_COCO_", "coco"),
                ("NEG_COCO_T_", "coco"),
                ("NEG_COCO_V_", "coco"),
                ("EXT_OID_", "oid"),
                ("EXTW_OID_", "oid"),
            ):
                if base.startswith(pfx):
                    seen[key].add(base[len(pfx) :])
            if stem.startswith(("EXT_TACO_", "EXTW_TACO_")) and stem.endswith("_PRT"):
                raw_id = base.split("_TACO_", 1)[1]
                seen["taco_prt"].add(raw_id)
    return seen


def harvest_extra_avn_cones(
    dataset_dir: Path,
    work_dir: Path,
    seen_avn: set[str],
    max_new_frames: int = 1800,
) -> int:
    marker = dataset_dir / ".extw_avn_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXTW_AVN cones/barricades already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [1/4] Harvesting Unseen nuScenes + Argoverse 2 Cones & Barricades (EXTW_AVN_*) ===", flush=True)
    per_shard = max(1, (max_new_frames + 1) // 2)
    written_total = 0

    for shard_name in ("train_000.tar", "train_001.tar"):
        tr_tar = hed.download_file(
            f"https://huggingface.co/datasets/Aryan006/cone-distance-v1/resolve/main/shards/{shard_name}",
            work_dir / f"extw_{shard_name}",
            timeout=300,
        )
        kept = 0
        with tarfile.open(tr_tar, "r") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            lbl_names = [n for n in members if "/labels/" in n and n.endswith(".txt")]
            # Use a distinct deterministic hash seed so unseen cones sort to the front, prioritizing cones!
            lbl_names.sort(key=lambda n: hed.deterministic_hash_float(f"extw_avn:{n}"))

            # Two-pass scan inside the tar: pass 0 prioritizes frames containing `traffic_cone` (src_cid == 0),
            # pass 1 fills any remaining quota with `barricade` frames!
            for require_cone in (True, False):
                if kept >= per_shard:
                    break
                for lbl_name in lbl_names:
                    if kept >= per_shard:
                        break
                    clean_id = Path(lbl_name).stem
                    if clean_id in seen_avn:
                        continue
                    f_lbl = tf.extractfile(members[lbl_name])
                    if f_lbl is None:
                        continue
                    raw_lines = f_lbl.read().decode("utf-8", errors="replace").splitlines()
                    parsed_norm: list[tuple[int | None, float, float, float, float]] = []
                    has_cone = False
                    has_barrier = False
                    for line in raw_lines:
                        parts = line.split()
                        if len(parts) != 5:
                            continue
                        src_cid = int(parts[0])
                        cx, cy, bw, bh = (float(v) for v in parts[1:])
                        target = hed.AVN_ID_MAP.get(src_cid)
                        if target == "traffic_cone":
                            has_cone = True
                        elif target == "barricade":
                            has_barrier = True
                        cid = CLASS_TO_ID[target] if target else None
                        parsed_norm.append((cid, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))

                    if require_cone and not has_cone:
                        continue
                    if not (has_cone or has_barrier):
                        continue

                    stem_base = lbl_name.replace("/labels/", "/images/")[:-4]
                    img_member = next((members[stem_base + ext] for ext in (".jpg", ".jpeg", ".png") if stem_base + ext in members), None)
                    if img_member is None:
                        continue
                    f_img = tf.extractfile(img_member)
                    if f_img is None:
                        continue
                    img = hed.decode_image_matching_dims(f_img.read())
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    pboxes = [(cid, x1 * w, y1 * h, x2 * w, y2 * h) for cid, x1, y1, x2, y2 in parsed_norm]
                    wrote = hed.write_sample(
                        dataset_dir, img, pboxes, "train", f"EXTW_AVN_{clean_id}", make_portrait=True
                    )
                    if wrote > 0:
                        seen_avn.add(clean_id)
                        kept += 1
                        written_total += wrote
        tr_tar.unlink(missing_ok=True)

    marker.write_text(json.dumps({"train": written_total}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXTW_AVN cones & barricades: train={written_total}", flush=True)
    return written_total


def expand_taco_portrait_crops(dataset_dir: Path, seen_taco_prt: set[str]) -> int:
    """Create missing 9:16 portrait crops (`EXTW_TACO_*_PRT`) for existing landscape `EXT_TACO_*` train images."""

    marker = dataset_dir / ".extw_taco_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXTW_TACO portrait litter expansion already done: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [2/4] Expanding TACO Street Litter 9:16 Portrait Crops (EXTW_TACO_*_PRT) ===", flush=True)
    train_img_dir = dataset_dir / "images" / "train"
    written = 0
    for img_path in sorted(train_img_dir.glob("EXT_TACO_*.jpg")):
        if img_path.stem.endswith("_PRT"):
            continue
        raw_id = img_path.stem[len("EXT_TACO_") :]
        if raw_id in seen_taco_prt:
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w <= round(h * 9 / 16) + 16:
            continue

        lbl_path = dataset_dir / "labels" / "train" / f"{img_path.stem}.txt"
        ign_path = dataset_dir / "ignore" / "train" / f"{img_path.stem}.txt"
        pboxes: list[tuple[int | None, float, float, float, float]] = []
        for cid, x1, y1, x2, y2 in pcf._read_yolo_boxes(lbl_path):
            pboxes.append((cid, x1 * w, y1 * h, x2 * w, y2 * h))
        for _cid, x1, y1, x2, y2 in pcf._read_yolo_boxes(ign_path):
            pboxes.append((None, x1 * w, y1 * h, x2 * w, y2 * h))
        if not any(b[0] is not None for b in pboxes):
            continue

        left, right = hed.compute_target_portrait_window(w, h, pboxes, f"extw_taco:{raw_id}")
        prt_img = img[:, left:right]
        prt_lbls, prt_igns = hed.crop_boxes_to_window(pboxes, left, right, h)
        if not prt_lbls:
            continue
        ok, enc = cv2.imencode(".jpg", prt_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            continue
        out_stem = f"EXTW_TACO_{raw_id}_PRT"
        (dataset_dir / "labels" / "train" / f"{out_stem}.txt").write_text("\n".join(prt_lbls) + "\n", encoding="utf-8")
        (dataset_dir / "ignore" / "train" / f"{out_stem}.txt").write_text(
            ("\n".join(prt_igns) + "\n") if prt_igns else "", encoding="utf-8"
        )
        (dataset_dir / "images" / "train" / f"{out_stem}.jpg").write_bytes(enc.tobytes())
        seen_taco_prt.add(raw_id)
        written += 1

    marker.write_text(json.dumps({"train": written}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXTW_TACO portrait expansion: train={written}", flush=True)
    return written


def harvest_extra_coco_weak(
    dataset_dir: Path,
    work_dir: Path,
    seen_coco: set[str],
    max_images: int = 1350,
    workers: int = 28,
) -> int:
    marker = dataset_dir / ".extw_coco_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXTW_COCO weak-class boost already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [3/4] Harvesting Unseen COCO 2017 Potted-Plant & Rare Furniture Frames (EXTW_COCO_*) ===", flush=True)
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
    images.sort(key=lambda info: hed.deterministic_hash_float(f"extw_coco:{info['file_name']}"))

    tracker: Counter = Counter()
    selected: list[tuple[dict, list[tuple[int | None, float, float, float, float]]]] = []
    for info in images:
        boxes: list[tuple[int | None, float, float, float, float]] = []
        wanted: set[str] = set()
        for ann in anns_by_img[int(info["id"])]:
            bb = ann.get("bbox")
            if not bb or len(bb) != 4 or bb[2] <= 0 or bb[3] <= 0:
                continue
            x1, y1, bw, bh = (float(v) for v in bb)
            target = cat_id_to_target.get(int(ann["category_id"]))
            if target is None or int(ann.get("iscrowd", 0)) == 1:
                boxes.append((None, x1, y1, x1 + bw, y1 + bh))
            else:
                boxes.append((CLASS_TO_ID[target], x1, y1, x1 + bw, y1 + bh))
                if target in WEAK_COCO_QUOTAS and tracker[target] < WEAK_COCO_QUOTAS[target]:
                    wanted.add(target)
        if not wanted:
            continue
        selected.append((info, boxes))
        for c in wanted:
            tracker[c] += 1
        if len(selected) >= max_images or all(tracker[c] >= q for c, q in WEAK_COCO_QUOTAS.items()):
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
        return hed.write_sample(dataset_dir, img, boxes, "train", f"EXTW_COCO_{stem_id}", make_portrait=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        written = sum(pool.map(_fetch, selected))

    marker.write_text(json.dumps({"train": written, "quotas": dict(tracker)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXTW_COCO weak-class boost: train={written}", flush=True)
    return written


def _stream_unseen_oid_weak(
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
                target = WEAK_OID_MID_TO_CLASS.get(mid)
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
                rel_area = (xmax - xmin) * (ymax - ymin)
                # For Plastic bag (`/m/05gqfk` -> `trash`), keep medium ground-scale bags (`0.4% .. 45%` of frame).
                if mid == "/m/05gqfk" and not (0.004 <= rel_area <= 0.45):
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                norm_boxes.append((CLASS_TO_ID[target], xmin, ymin, xmax, ymax))
                if target in quotas and tracker[target] < quotas[target]:
                    wanted.add(target)

            if has_depiction_focus or not wanted:
                continue
            seen_oid.add(image_id)
            selected.append((oid_s3_split, image_id, norm_boxes))
            for c in wanted:
                tracker[c] += 1
            if len(selected) >= max_total_images or all(tracker[c] >= q for c, q in quotas.items()):
                break
    return selected


def harvest_extra_oid_weak(
    dataset_dir: Path,
    seen_oid: set[str],
    max_images: int = 1550,
    workers: int = 28,
) -> int:
    marker = dataset_dir / ".extw_oid_done.json"
    if marker.exists():
        stats = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[SKIP] EXTW_OID weak-class boost already harvested: {stats}", flush=True)
        return int(stats.get("train", 0))

    print("\n=== [4/4] Harvesting Unseen Open Images V6/V7 Scooter/Plant/Trash/Bin/Wheelchair (EXTW_OID_*) ===", flush=True)
    tracker: Counter = Counter()
    items = _stream_unseen_oid_weak(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        "test",
        seen_oid,
        WEAK_OID_QUOTAS,
        tracker,
        max_total_images=min(650, max_images),
    )
    if len(items) < max_images and not all(tracker[c] >= q for c, q in WEAK_OID_QUOTAS.items()):
        items.extend(
            _stream_unseen_oid_weak(
                "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
                "train",
                seen_oid,
                WEAK_OID_QUOTAS,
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
        return hed.write_sample(dataset_dir, img, pboxes, "train", f"EXTW_OID_{img_id}", make_portrait=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        written = sum(pool.map(_fetch, items))

    marker.write_text(json.dumps({"train": written, "quotas": dict(tracker)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] EXTW_OID weak-class boost: train={written}", flush=True)
    return written


def save_weak_delta_tar(dataset_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name(tar_path.name + ".partial")
    added = 0
    with tarfile.open(partial, "w") as tf:
        for kind in ("images", "labels", "ignore"):
            folder = dataset_dir / kind / "train"
            if not folder.exists():
                continue
            for path in sorted(folder.glob("EXTW_*")):
                tf.add(path, arcname=f"{dataset_dir.name}/{kind}/train/{path.name}")
                added += 1
        for marker in sorted(dataset_dir.glob(".extw_*_done.json")):
            tf.add(marker, arcname=f"{dataset_dir.name}/{marker.name}")
    partial.replace(tar_path)
    print(f"[CACHED] Saved {added} EXTW_* files ({tar_path.stat().st_size / (1024**3):.2f} GiB) -> {tar_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harvest targeted weak-class training delta (EXTW_*).")
    parser.add_argument("--output", type=Path, default=Path("datasets/colab_finetune"), help="Target YOLO dataset root.")
    parser.add_argument("--work", type=Path, default=Path("/content/extw_harvest_work"), help="Scratch download dir.")
    parser.add_argument("--cache-tar", type=Path, default=None, help="Optional Google Drive delta .tar cache path.")
    parser.add_argument("--workers", type=int, default=28, help="HTTP download worker threads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hed.ensure_split_dirs(args.output)

    if args.cache_tar and args.cache_tar.exists():
        if not any((args.output / "images" / "train").glob("EXTW_*.jpg")):
            print(f"Restoring cached weak-class delta tar {args.cache_tar} -> {args.output.parent} ...", flush=True)
            with tarfile.open(args.cache_tar, "r") as tf:
                tf.extractall(args.output.parent)
            print("Restored weak-class delta from cache!", flush=True)
            return

    args.work.mkdir(parents=True, exist_ok=True)
    seen = collect_existing_source_ids(args.output)
    print(
        f"Existing source IDs excluded from harvesting: avn={len(seen['avn'])}, "
        f"coco={len(seen['coco'])}, oid={len(seen['oid'])}, taco_prt={len(seen['taco_prt'])}",
        flush=True,
    )

    stats = {
        "avn_cones": harvest_extra_avn_cones(args.output, args.work, seen["avn"]),
        "taco_prt": expand_taco_portrait_crops(args.output, seen["taco_prt"]),
        "coco_weak": harvest_extra_coco_weak(args.output, args.work, seen["coco"], workers=args.workers),
        "oid_weak": harvest_extra_oid_weak(args.output, seen["oid"], workers=args.workers),
    }
    print(f"\n=== Weak-Class Delta Harvest Summary: {stats} (total new train samples={sum(stats.values())}) ===", flush=True)
    shutil.rmtree(args.work, ignore_errors=True)
    if args.cache_tar:
        save_weak_delta_tar(args.output, args.cache_tar)


if __name__ == "__main__":
    main()
