"""Build a compact 31-class fine-tuning dataset inside Google Colab directly from AI Hub.

Designed for fast Colab A100/L4 fine-tuning without running out of `/content` disk space:
1. Streams selected bounding-box archives of AI Hub dataset 189 (인도보행 영상) one zip at a
   time: converts frames with rare/weak classes (plus a replay share of common frames and
   held-out test folders) to 640px/1280px JPEGs, then deletes the raw unpacked images
   immediately before fetching the next archive.
2. Downloads the small JSON label archives of AI Hub dataset 159 (1인칭 시점 보행영상,
   Average_stature/out), maps the 3 new sidewalk hazard classes (`traffic_cone`, `trash`,
   `trash_bin`) plus matching sidewalk classes, and streams the image archives one at a time.
3. Runs the existing 28-class `YOLO11m` (`best.pt`) over the dataset-159 train/val frames to
   fill in unlabeled sidewalk objects (`traffic_light`, `traffic_sign`, `wheelchair`, `dog`,
   `pole`, etc.) and refine generic `car` boxes into `truck` or `bus`, preventing forgetting.
4. Writes LVIS repeat-factor balanced `train_balanced.txt`, `val_subset.txt`,
   `data_finetune.yaml` (31 classes), and `data_fp_test.yaml` (first-person validation set),
   and optionally caches the ready dataset as a single `.tar` on Google Drive.

Usage inside Colab:
    # 1) Inspect dataset-159 category names in ~30s before downloading images:
    python scripts/prepare_colab_finetune.py --inspect-only

    # 2) Build dataset (or unpack from --cache-tar on Google Drive if already built):
    python scripts/prepare_colab_finetune.py \
        --cache-tar /content/drive/MyDrive/gilnun_sidewalk/finetune_31c.tar
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import getpass
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tarfile
from types import SimpleNamespace

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import convert_cvat_to_yolo as cvat_yolo  # noqa: E402
import convert_first_person as fp_yolo  # noqa: E402
import download_aihub as aihub  # noqa: E402


BASE_CLASSES: list[str] = list(cvat_yolo.CLASSES)  # 0..27
NEW_CLASSES: list[str] = [
    "traffic_cone",  # 28: 라바콘
    "trash",         # 29: 노상 쓰레기 / 적치물
    "trash_bin",     # 30: 바퀴 달린 쓰레기 수거함 / 쓰레기통
]
NAV_V4_CLASSES: list[str] = [
    "crosswalk",     # 31: 횡단보도 노면 (줄무늬)
    "door",          # 32: 건물·상점 출입문 / 유리문
    "stairs",        # 33: 오르막·내리막 계단
]
SURFACE_OR_PORTAL_CLASSES: set[str] = set(NAV_V4_CLASSES)
ALL_CLASSES: list[str] = BASE_CLASSES + NEW_CLASSES
ALL_34_CLASSES: list[str] = ALL_CLASSES + NAV_V4_CLASSES
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ALL_CLASSES)}
ALL_34_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ALL_34_CLASSES)}

# Classes whose frames are always kept (100%) from sidewalk shards to sharpen weak/rare recall.
PRIORITY_CLASSES: set[str] = {
    "scooter",
    "wheelchair",
    "stroller",
    "traffic_light",
    "bollard",
    "bench",
    "movable_signage",
    "potted_plant",
    "parking_meter",
    "stop",
    "table",
    "barricade",
    "chair",
    "fire_hydrant",
    "kiosk",
    "carrier",
    "dog",
    "traffic_light_controller",
    "power_controller",
    *NEW_CLASSES,
}

# Normalized (lowercase, punctuation stripped) aliases for dataset-159 category names.
NEW_CLASS_ALIASES: dict[str, str] = {
    # traffic_cone (라바콘)
    "lavacone": "traffic_cone",
    "lavacon": "traffic_cone",
    "rubbercone": "traffic_cone",
    "trafficcone": "traffic_cone",
    "safetycone": "traffic_cone",
    "colorcone": "traffic_cone",
    "pecone": "traffic_cone",
    "cone": "traffic_cone",
    # trash (길에 놓인 쓰레기)
    "garbage": "trash",
    "trash": "trash",
    "litter": "trash",
    "waste": "trash",
    "garbagebag": "trash",
    "trashbag": "trash",
    "wastebag": "trash",
    "burlapbag": "trash",
    "plasticbag": "trash",
    # trash_bin (바퀴 달린 쓰레기 수거함 / 쓰레기통)
    "wheeliebin": "trash_bin",
    "wheeledbin": "trash_bin",
    "trashbin": "trash_bin",
    "trashcan": "trash_bin",
    "garbagebin": "trash_bin",
    "garbagecan": "trash_bin",
    "wastebin": "trash_bin",
    "wastebasket": "trash_bin",
    "wastecontainer": "trash_bin",
    "garbagecontainer": "trash_bin",
    "recyclingbin": "trash_bin",
    "recyclebin": "trash_bin",
    "foodwastebin": "trash_bin",
    "collectionbin": "trash_bin",
    "collectionbox": "trash_bin",
    "dustbin": "trash_bin",
    "dumpster": "trash_bin",
}

WEAK_PSEUDO_CLASSES: set[str] = {
    "parking_meter",
    "traffic_light_controller",
    "power_controller",
    "carrier",
    "table",
    "chair",
    "bench",
    "barricade",
    "scooter",
    "potted_plant",
    "pole",
    "tree_trunk",
    "movable_signage",
}

# Korean-specific sidewalk furniture classes that should never be pseudo-labeled onto foreign `EXT_*` street scenes.
KOREAN_ONLY_PSEUDO_BLOCK: set[str] = {
    "stop",                      # Korean bus-stop sign/shelter
    "kiosk",                     # Korean street kiosk
    "traffic_light_controller",  # Korean signal controller box
    "power_controller",          # Korean ground transformer box
    "movable_signage",           # Korean standing store signboard (입간판)
}

# Exhaustively human-annotated classes per external dataset prefix (`EXT_*`, `EXTW_*`, and `EXT3_*` deltas).
EXT_EXHAUSTIVE_BY_PREFIX: dict[str, set[str]] = {
    "EXT_BDD_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
    },
    "EXT3_BDD_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
    },
    "EXT_EXD_": {
        "person", "car", "bus", "bicycle", "motorcycle", "table", "chair", "dog",
    },
    "EXT_AVN_": {
        "traffic_cone", "barricade",
    },
    "EXTW_AVN_": {
        "traffic_cone", "barricade",
    },
    "EXT_TACO_": {
        "trash",
    },
    "EXTW_TACO_": {
        "trash",
    },
    "EXT_COCO_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
        "bench", "potted_plant", "parking_meter", "table", "chair", "fire_hydrant", "carrier", "dog",
    },
    "EXTW_COCO_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
        "bench", "potted_plant", "parking_meter", "table", "chair", "fire_hydrant", "carrier", "dog",
    },
    "EXT3_COCO_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
        "bench", "potted_plant", "parking_meter", "table", "chair", "fire_hydrant", "carrier", "dog",
    },
    "EXT4_ROD_": {
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_sign", "pole",
        "bench", "tree_trunk", "potted_plant", "barricade", "chair", "fire_hydrant", "dog",
        "power_controller", "traffic_cone", "trash_bin", "crosswalk", "stairs",
    },
    "EXT4_CDS_": {
        "crosswalk",
    },
}

# Clutter-prone indoor/foliage classes that must never be pseudo-labeled onto sparse external images (`EXT_OID_*`, `EXT_TACO_*`).
NON_EXHAUSTIVE_EXT_PSEUDO_BLOCK: set[str] = {
    "potted_plant",
    "dog",
    "table",
    "chair",
    "trash",
}

# Classes monitored for false-positive hallucinations on exhaustive `IN_*` and `EXT*_COCO_*` train frames.
EXHAUSTIVE_HARD_FP_CLASSES: set[str] = {
    "potted_plant",
    "dog",
    "table",
    "bollard",
    "traffic_cone",
}

WEAK_HARD_MINE_CLASSES: set[str] = {
    "traffic_cone",
    "potted_plant",
    "trash",
    "barricade",
    "scooter",
    "trash_bin",
    "bollard",
    "wheelchair",
    "stroller",
    "bench",
    "chair",
    "table",
    "carrier",
    "truck",
    "bus",
    "traffic_light",
    "crosswalk",
    "door",
    "stairs",
}

NAV_TEST_SCORED_BY_PREFIX: dict[str, list[str]] = {
    "EXT4_ROD_": [
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_sign", "pole",
        "bench", "tree_trunk", "potted_plant", "barricade", "chair", "fire_hydrant", "dog",
        "power_controller", "traffic_cone", "trash_bin", "crosswalk", "stairs",
    ],
    "EXT4_CDS_": [
        "crosswalk",
    ],
    "EXT4_OID_": [
        "door", "stairs",
    ],
}

EXT_TEST_SCORED_BY_PREFIX: dict[str, list[str]] = {
    "EXT_BDD_": [
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
    ],
    "EXT_EXD_": [
        "person", "car", "bus", "bicycle", "motorcycle", "table", "chair", "dog",
    ],
    "EXT_AVN_": [
        "traffic_cone", "barricade", "traffic_sign",
    ],
    "EXT_TACO_": [
        "trash",
    ],
    "EXT_COCO_": [
        "person", "car", "truck", "bus", "bicycle", "motorcycle", "traffic_light", "traffic_sign",
        "bench", "potted_plant", "parking_meter", "table", "chair", "fire_hydrant", "carrier", "dog",
    ],
    "EXT_OID_": [
        "wheelchair", "trash_bin", "scooter", "fire_hydrant", "parking_meter",
    ],
}

DEFAULT_OUTPUT = Path("datasets/colab_finetune")
DEFAULT_WORK = Path("datasets/aihub_colab_work")
DEFAULT_TEACHER = Path("runs/sidewalk/yolo11m_sidewalk/weights/best.pt")


def normalize_key(name: str) -> str:
    return "".join(ch for ch in name.lower().strip() if ch.isalnum())


def build_fp_category_map(extra_mappings: list[str], include_new_classes: bool = True) -> dict[str, str]:
    """Return a lookup dict mapping normalized dataset-159 category names to target classes."""

    mapping = {normalize_key(k): v for k, v in fp_yolo.CATEGORY_MAP.items()}
    if include_new_classes:
        mapping.update(NEW_CLASS_ALIASES)
    for item in extra_mappings:
        if "=" not in item:
            raise SystemExit(f"Invalid --extra-map {item!r}; expected RAW_NAME=TARGET_CLASS")
        raw, target = (part.strip() for part in item.split("=", 1))
        if target not in CLASS_TO_ID:
            raise SystemExit(f"Unknown target class {target!r} in --extra-map. Valid: {', '.join(ALL_CLASSES)}")
        mapping[normalize_key(raw)] = target
    return mapping


def resolve_fp_category(raw_name: str, norm_map: dict[str, str]) -> str | None:
    return norm_map.get(normalize_key(raw_name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream and prepare 31-class fine-tuning data in Colab.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output YOLO dataset directory.")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="Temporary download work directory.")
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER, help="Existing 28-class YOLO11m best.pt.")
    parser.add_argument(
        "--cache-tar",
        type=Path,
        default=None,
        help="Optional .tar path on Google Drive. Unpacks if it exists; writes it after building if not.",
    )
    parser.add_argument(
        "--sidewalk-shards",
        type=int,
        default=6,
        help="How many of the 30 인도보행 바운딩박스 archives to stream for 28-class replay (0..30).",
    )
    parser.add_argument(
        "--sidewalk-common-ratio",
        type=float,
        default=0.35,
        help="Share of common-only sidewalk frames kept (frames with priority/weak classes are 100%% kept).",
    )
    parser.add_argument(
        "--fp-common-ratio",
        type=float,
        default=0.12,
        help="Share of common-only dataset-159 training frames kept (new/priority class frames are 100%% kept).",
    )
    parser.add_argument(
        "--fp-max-train-shards",
        type=int,
        default=0,
        help="Cap dataset-159 Training image archives (0 = all matching Average_stature/out archives).",
    )
    parser.add_argument(
        "--fp-max-val-shards",
        type=int,
        default=0,
        help="Cap dataset-159 Validation image archives (0 = all matching Average_stature/out archives).",
    )
    parser.add_argument(
        "--fp-train-keys",
        default="",
        help="Optional comma-separated AI Hub file keys for dataset-159 Training image archives.",
    )
    parser.add_argument(
        "--fp-val-keys",
        default="",
        help="Optional comma-separated AI Hub file keys for dataset-159 Validation image archives.",
    )
    parser.add_argument(
        "--no-new-classes",
        action="store_true",
        help="Keep the 28-class schema instead of adding traffic_cone, trash, trash_bin.",
    )
    parser.add_argument(
        "--include-nav-v4",
        action="store_true",
        help="Expand taxonomy from 31 to 34 classes by appending crosswalk (31), door (32), and stairs (33).",
    )
    parser.add_argument(
        "--nav-specialist-teacher",
        type=Path,
        default=None,
        help="Optional 34-class navigation specialist checkpoint to back-fill crosswalk/door/stairs on non-EXT4 train/val frames.",
    )
    parser.add_argument(
        "--extra-map",
        action="append",
        default=[],
        metavar="RAW=CLASS",
        help="Additional dataset-159 category_name mapping (repeatable, e.g. --extra-map cone_plastic=traffic_cone).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Download only dataset-159 JSON labels, print category counts/mappings, and exit.",
    )
    parser.add_argument(
        "--skip-pseudo",
        action="store_true",
        help="Skip teacher pseudo-labeling (useful on Mac before uploading tar so Colab GPU runs pseudo-labeling).",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Skip AI Hub downloads; run teacher pseudo-labeling + balanced list generation on existing --output.",
    )
    parser.add_argument("--train-size", type=int, default=640, help="Long side for train/val JPEGs.")
    parser.add_argument("--test-size", type=int, default=1280, help="Long side for test/fp_test JPEGs.")
    parser.add_argument("--quality", type=int, default=90, help="Saved JPEG quality.")
    parser.add_argument("--val-images", type=int, default=5000, help="Max images in val_subset.txt.")
    parser.add_argument("--repeat-threshold", type=float, default=0.08, help="LVIS repeat-factor threshold.")
    parser.add_argument("--max-repeat", type=float, default=8.0, help="Max repeat factor per image.")
    parser.add_argument(
        "--neg-repeat",
        type=float,
        default=1.5,
        help="Repeat factor for empty-label indoor/hard-negative frames (IN_*, NEG_*) in train_balanced.txt.",
    )
    parser.add_argument(
        "--indoor-pos-repeat",
        type=float,
        default=1.0,
        help="Minimum repeat factor for positive indoor training frames (IN_*) so indoor plants/furniture stay sharp.",
    )
    parser.add_argument(
        "--boost-class",
        action="append",
        default=[],
        metavar="CLASS=FACTOR",
        help="Minimum repeat-factor floor for targeted weak classes (repeatable, e.g. --boost-class traffic_cone=2.8).",
    )
    parser.add_argument(
        "--hard-mine-weights",
        type=Path,
        default=None,
        help="Optional trained checkpoint to mine hard FN/FP frames strictly inside `images/train` for replay boost.",
    )
    parser.add_argument("--pseudo-imgsz", type=int, default=960, help="Inference image size for teacher pseudo-labeling.")
    parser.add_argument("--pseudo-batch", type=int, default=64, help="Batch size for teacher pseudo-labeling.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="CPU worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def get_api_key() -> str:
    key = os.environ.get("AIHUB_APIKEY", "").strip()
    if key:
        print("Using AI Hub API key from AIHUB_APIKEY.")
        return key
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("AIHUB_APIKEY="):
                val = line.split("=", 1)[1].strip().strip("\"'")
                if val:
                    print("Using AI Hub API key from .env.")
                    return val
    key = getpass.getpass("AI Hub API key (input hidden): ").strip()
    if not key:
        raise SystemExit("An AI Hub API key is required.")
    return key


def pick_evenly_spaced(items: list, count: int) -> list:
    if count <= 0:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    indices = sorted({round(i * (len(items) - 1) / (count - 1)) for i in range(count)})
    return [items[i] for i in indices]


def fetch_one(remote: aihub.RemoteFile, dataset_key: int, out_dir: Path, work_dir: Path, api_key: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    ns = SimpleNamespace(dataset_key=dataset_key, out=out_dir, work=work_dir, keep_tree=False)
    aihub.fetch(remote, ns, api_key)


def _convert_fp_job(job: tuple) -> bool:
    image_path, stem, boxes, output, split, size, quality, norm_map, active_ids = job
    cv2.setNumThreads(1)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    height, width = image.shape[:2]

    labels, ignored = [], []
    for box in boxes:
        coords = box.get("box") or {}
        if coords.get("w", 0) <= 0 or coords.get("h", 0) <= 0:
            continue
        target = resolve_fp_category(box.get("category_name", ""), norm_map)
        if target is not None and target in active_ids:
            labels.append(fp_yolo.yolo_line(active_ids[target], coords, width, height))
        else:
            ignored.append(fp_yolo.yolo_line(-1, coords, width, height))

    scale = size / max(width, height)
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    encoded, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not encoded:
        return False

    (output / "labels" / split / f"{stem}.txt").write_text("".join(f"{line}\n" for line in labels), encoding="utf-8")
    (output / "ignore" / split / f"{stem}.txt").write_text("".join(f"{line}\n" for line in ignored), encoding="utf-8")
    dest_img = output / "images" / split / f"{stem}.jpg"
    partial = dest_img.with_name(dest_img.name + ".tmp")
    partial.write_bytes(data.tobytes())
    partial.replace(dest_img)
    return True


def load_fp_annotations(label_dir: Path, viewpoint: str = "Average_stature", place: str = "out") -> tuple[dict[str, tuple[str, str, list[dict]]], Counter]:
    """Index dataset-159 JSON labels under `label_dir` for matching against streamed image shards.

    Returns `(lookup, category_counts)` where `lookup` maps both `<json_stem>__<img_stem>` and
    unambiguous `<img_stem>` to `(canonical_stem, video_stem, boxes)`.
    """

    json_paths = [
        p for p in sorted(label_dir.rglob("*.json"))
        if viewpoint in p.parts and place in p.parts
    ]
    if not json_paths:
        # Fallback if the archive extracted without viewpoint/place parent folders.
        json_paths = sorted(label_dir.rglob("*.json"))

    canonical_frames: dict[str, tuple[str, list[dict]]] = {}
    short_key_To_canonical: dict[str, str | None] = {}
    kinds: Counter = Counter()

    for label_path in json_paths:
        try:
            payload = json.loads(label_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        annotation = payload.get("annotation") or {}
        for frame in annotation.get("annotations") or []:
            atch = frame.get("atchOrgFileName")
            if not atch:
                continue
            short_name = Path(atch).stem
            canonical = f"{label_path.stem}__{short_name}"
            boxes = frame.get("box") or []
            if len(boxes) >= len(canonical_frames.get(canonical, ("", []))[1]):
                canonical_frames[canonical] = (label_path.stem, boxes)
            if short_name not in short_key_To_canonical:
                short_key_To_canonical[short_name] = canonical
            elif short_key_To_canonical[short_name] != canonical:
                short_key_To_canonical[short_name] = None

    for _video_stem, boxes in canonical_frames.values():
        for box in boxes:
            kinds[box.get("category_name", "")] += 1

    lookup: dict[str, tuple[str, str, list[dict]]] = {}
    for canonical, (video_stem, boxes) in canonical_frames.items():
        lookup[canonical] = (canonical, video_stem, boxes)
    for short_name, canonical in short_key_To_canonical.items():
        if canonical is not None and short_name not in lookup:
            video_stem, boxes = canonical_frames[canonical]
            lookup[short_name] = (canonical, video_stem, boxes)
    return lookup, kinds


def print_fp_inspection(kinds: Counter, norm_map: dict[str, str], include_new: bool) -> None:
    print(f"\n{'raw category_name':<26}{'boxes':>10}  {'mapped class':<24}status")
    print("-" * 74)
    matched_targets: Counter = Counter()
    for kind, count in kinds.most_common(60):
        target = resolve_fp_category(kind, norm_map)
        if target:
            matched_targets[target] += count
            tag = "NEW" if target in NEW_CLASSES else "mapped"
            print(f"{kind:<26}{count:>10}  {target:<24}{tag}")
        else:
            print(f"{kind:<26}{count:>10}  {'(ignored)':<24}-")
    if include_new:
        missing_new = [cls for cls in NEW_CLASSES if matched_targets[cls] == 0]
        if missing_new:
            print(
                f"\n[!] Notice: No boxes matched {', '.join(missing_new)} yet. "
                "Check the raw category_name table above and pass --extra-map RAW_NAME=TARGET_CLASS if needed."
            )
        else:
            summary = ", ".join(f"{cls}: {matched_targets[cls]} boxes" for cls in NEW_CLASSES)
            print(f"\n[OK] Matched all 3 new hazard classes ({summary}).")


def stream_sidewalk_shards(args: argparse.Namespace, api_key: str, active_ids: dict[str, int]) -> None:
    if args.sidewalk_shards <= 0:
        return

    all_files = [r for r in aihub.list_files(189) if r.folder == aihub.nfc("바운딩박스")]
    chosen = pick_evenly_spaced(all_files, args.sidewalk_shards)
    done_dir = args.work / "done_189"
    done_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    priority_ids = {active_ids[name] for name in PRIORITY_CLASSES if name in active_ids}
    sizes = {"train": args.train_size, "val": args.train_size, "test": args.test_size}

    print(f"\n=== Source A: Streaming {len(chosen)}/{len(all_files)} 인도보행 바운딩박스 archives ===")
    for idx, remote in enumerate(chosen, start=1):
        marker = done_dir / remote.key
        if marker.exists():
            print(f"[{idx}/{len(chosen)}] {remote.name}: already converted, skipping.")
            continue

        shard_raw = args.work / f"raw_189_{remote.key}"
        if shard_raw.exists():
            shutil.rmtree(shard_raw)
        print(f"\n[{idx}/{len(chosen)}] Fetching {remote.name} (~{remote.size / aihub.GIB:.1f} GB)...")
        fetch_one(remote, 189, shard_raw, args.work / "dl_189", api_key)

        xml_paths = sorted(shard_raw.rglob("*.xml"))
        with ProcessPoolExecutor(args.workers) as pool:
            items = [item for sub in pool.map(cvat_yolo.read_annotations, xml_paths, chunksize=4) for item in sub]

        work: list[tuple[cvat_yolo.ImageItem, str]] = []
        seen_keys: set[str] = set()
        for item in items:
            if item.key in seen_keys:
                continue
            seen_keys.add(item.key)
            split = cvat_yolo.assign_split(item.key)
            if split in {"train", "val"}:
                item_classes = {int(line.split()[0]) for line in item.labels}
                has_priority = bool(item_classes & priority_ids)
                rng = random.Random(f"{args.seed}:keep189:{item.key}")
                if not has_priority and rng.random() >= args.sidewalk_common_ratio:
                    continue
            work.append((item, split))

        batches = [work[i : i + 256] for i in range(0, len(work), 256)]
        with ProcessPoolExecutor(args.workers) as pool:
            for future in [pool.submit(cvat_yolo.convert_batch, b, args.output, sizes, args.quality) for b in batches]:
                future.result()

        shutil.rmtree(shard_raw, ignore_errors=True)
        marker.write_text(json.dumps({"name": remote.name, "kept": len(work)}) + "\n", encoding="utf-8")
        free_gb = shutil.disk_usage(args.output).free / aihub.GIB
        print(f"Converted {len(work)} frames from {remote.name} and deleted raw files (free disk: {free_gb:.1f} GiB).")


def stream_first_person(args: argparse.Namespace, api_key: str, norm_map: dict[str, str], active_ids: dict[str, int]) -> None:
    all_159 = aihub.list_files(159)
    label_files = [
        r for r in all_159
        if all(aihub.nfc(part) in r.path for part in ("BBOX", "라벨링", "Average_stature/out"))
    ]
    if not label_files:
        raise SystemExit("Could not find BBOX 라벨링 Average_stature/out files in AI Hub dataset 159.")

    label_root = args.work / "fp_labels"
    done_labels = args.work / "done_159_labels"
    done_labels.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Source B: Ensuring {len(label_files)} dataset-159 Average_stature/out JSON label archives ===")
    for remote in label_files:
        marker = done_labels / remote.key
        if marker.exists():
            continue
        target = label_root / remote.path / Path(remote.name).stem
        fetch_one(remote, 159, target, args.work / "dl_159_labels", api_key)
        marker.touch()

    train_label_dirs = [p for p in label_root.rglob("*") if p.is_dir() and "1.Training" in str(p)] or [label_root]
    val_label_dirs = [p for p in label_root.rglob("*") if p.is_dir() and "2.Validation" in str(p)] or [label_root]

    train_lookup, train_kinds = load_fp_annotations(
        label_root / "1.Training" if (label_root / "1.Training").exists() else train_label_dirs[0]
    )
    val_lookup, val_kinds = load_fp_annotations(
        label_root / "2.Validation" if (label_root / "2.Validation").exists() else val_label_dirs[0]
    )
    print(f"Indexed {len(train_lookup)} Training keys and {len(val_lookup)} Validation keys (Average_stature/out).")
    print_fp_inspection(train_kinds + val_kinds, norm_map, include_new=not args.no_new_classes)
    if args.inspect_only:
        # Also print new-class density by scene folder (Bridge, Building_area, Market, Park, Residential_area, School)
        for split_tag in ("1.Training", "2.Validation"):
            print(f"\n--- New/priority class counts by scene ({split_tag}) ---")
            for scene_dir in sorted(label_root.rglob("*")):
                if scene_dir.is_dir() and split_tag in str(scene_dir) and scene_dir.parent.name == "out":
                    _, skinds = load_fp_annotations(scene_dir)
                    c_cone = sum(cnt for k, cnt in skinds.items() if resolve_fp_category(k, norm_map) == "traffic_cone")
                    c_trash = sum(cnt for k, cnt in skinds.items() if resolve_fp_category(k, norm_map) == "trash")
                    c_bin = sum(cnt for k, cnt in skinds.items() if resolve_fp_category(k, norm_map) == "trash_bin")
                    print(f"  {scene_dir.name:<22} cone={c_cone:>6}  trash={c_trash:>6}  trash_bin={c_bin:>6}  total_boxes={sum(skinds.values()):>8}")
        return

    for split in ("train", "val", "fp_test"):
        for kind in ("images", "labels", "ignore"):
            (args.output / kind / split).mkdir(parents=True, exist_ok=True)

    train_img_files = [
        r for r in all_159
        if all(aihub.nfc(part) in r.path for part in ("1.Training", "BBOX", "원천", "Average_stature/out"))
    ]
    if args.fp_train_keys:
        wanted = {k.strip() for k in args.fp_train_keys.split(",") if k.strip()}
        train_img_files = [r for r in train_img_files if r.key in wanted]
    elif args.fp_max_train_shards > 0:
        train_img_files = pick_evenly_spaced(train_img_files, args.fp_max_train_shards)

    val_img_files = [
        r for r in all_159
        if all(aihub.nfc(part) in r.path for part in ("2.Validation", "BBOX", "원천", "Average_stature/out"))
    ]
    if args.fp_val_keys:
        wanted_val = {k.strip() for k in args.fp_val_keys.split(",") if k.strip()}
        val_img_files = [r for r in val_img_files if r.key in wanted_val]
    elif args.fp_max_val_shards > 0:
        val_img_files = pick_evenly_spaced(val_img_files, args.fp_max_val_shards)

    done_159 = args.work / "done_159_images"
    done_159.mkdir(parents=True, exist_ok=True)

    def process_fp_archives(remotes: list[aihub.RemoteFile], lookup: dict, is_eval: bool) -> None:
        for idx, remote in enumerate(remotes, start=1):
            marker = done_159 / f"{'eval' if is_eval else 'tr'}_{remote.key}"
            if marker.exists():
                print(f"[{idx}/{len(remotes)}] {remote.name}: already converted, skipping.")
                continue

            shard_raw = args.work / f"raw_159_{remote.key}"
            if shard_raw.exists():
                shutil.rmtree(shard_raw)
            print(f"\n[{idx}/{len(remotes)}] Fetching {remote.name} (~{remote.size / aihub.GIB:.1f} GB)...")
            fetch_one(remote, 159, shard_raw, args.work / "dl_159_img", api_key)

            jobs = []
            seen_canonical: set[str] = set()
            for img_path in sorted(shard_raw.rglob("*")):
                if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                hit = lookup.get(img_path.stem)
                if hit is None:
                    # Try matching with parent folder prefix `<video>__<frame>`
                    hit = lookup.get(f"{img_path.parent.name}__{img_path.stem}")
                if hit is None:
                    continue
                canonical, video_stem, boxes = hit
                if canonical in seen_canonical:
                    continue
                seen_canonical.add(canonical)

                out_stem = f"FP_{canonical}"
                if is_eval:
                    split = "fp_test"
                    size = args.test_size
                else:
                    mapped = {
                        resolve_fp_category(b.get("category_name", ""), norm_map)
                        for b in boxes
                    }
                    mapped.discard(None)
                    has_priority = bool(mapped & PRIORITY_CLASSES)
                    rng = random.Random(f"{args.seed}:keep159:{canonical}")
                    if not has_priority and rng.random() >= args.fp_common_ratio:
                        continue
                    # Split by video_stem so frames from one video stay in the same split.
                    split = "val" if random.Random(f"{args.seed}:vid:{video_stem}").random() < 0.1 else "train"
                    size = args.train_size

                jobs.append((img_path, out_stem, boxes, args.output, split, size, args.quality, norm_map, active_ids))

            written = 0
            if jobs:
                with ProcessPoolExecutor(args.workers) as pool:
                    written = sum(pool.map(_convert_fp_job, jobs, chunksize=32))

            shutil.rmtree(shard_raw, ignore_errors=True)
            marker.write_text(json.dumps({"name": remote.name, "written": written}) + "\n", encoding="utf-8")
            free_gb = shutil.disk_usage(args.output).free / aihub.GIB
            print(f"Converted {written} frames from {remote.name} and deleted raw files (free disk: {free_gb:.1f} GiB).")

    print(f"\n--- Streaming {len(train_img_files)} dataset-159 Training image archives ---")
    process_fp_archives(train_img_files, train_lookup, is_eval=False)
    print(f"\n--- Streaming {len(val_img_files)} dataset-159 Validation image archives (for evaluation) ---")
    process_fp_archives(val_img_files, val_lookup, is_eval=True)


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = _box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _overlaps(box: tuple[float, float, float, float], other: tuple[float, float, float, float]) -> bool:
    inter = _box_area((max(box[0], other[0]), max(box[1], other[1]), min(box[2], other[2]), min(box[3], other[3])))
    if inter <= 0:
        return False
    union = _box_area(box) + _box_area(other) - inter
    return inter / union >= 0.3 or inter / min(_box_area(box), _box_area(other)) >= 0.5


def _read_yolo_boxes(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            cls = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
            out.append((cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def _format_yolo_box(cls: int, x1: float, y1: float, x2: float, y2: float) -> str:
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def blocked_pseudo_classes_for_stem(
    stem: str,
    teacher_class_set: set[str],
    present_gt_names: set[str] | None = None,
) -> set[str] | None:
    """Return the set of classes the teacher must NOT add to `stem`, or `None` to skip `stem` entirely."""

    if stem.startswith(("IN_", "NEG_")):
        return None
    if stem.startswith("Bbox_"):
        # AI Hub 189 (`Bbox_*`) already has exhaustive 28-class human labels; only a 31/34-class teacher
        # needs to fill in classes beyond the base 28 (`traffic_cone`, `trash`, `trash_bin`, `crosswalk`, `door`, `stairs`).
        if not ((set(NEW_CLASSES) | set(NAV_V4_CLASSES)) & teacher_class_set):
            return None
        return set(BASE_CLASSES)
    if stem.startswith(("EXT_", "EXTW_", "EXT3_", "EXT4_")):
        for prefix, exhaustive_set in EXT_EXHAUSTIVE_BY_PREFIX.items():
            if stem.startswith(prefix):
                extra = NON_EXHAUSTIVE_EXT_PSEUDO_BLOCK if prefix.endswith(("_TACO_", "_CDS_")) else set()
                return exhaustive_set | KOREAN_ONLY_PSEUDO_BLOCK | extra
        return (present_gt_names or set()) | KOREAN_ONLY_PSEUDO_BLOCK | NON_EXHAUSTIVE_EXT_PSEUDO_BLOCK
    return set()


def pseudo_label_frames(args: argparse.Namespace, active_ids: dict[str, int]) -> None:
    """Fill missing unannotated labels using a 28-class or 31-class YOLO11m teacher checkpoint."""

    if not args.teacher.exists():
        print(f"[!] Teacher weights not found at {args.teacher}; skipping pseudo-labeling.")
        return

    from ultralytics import YOLO
    from vision.device import default_device

    model = YOLO(str(args.teacher))
    teacher_names = model.names
    teacher_class_set = set(teacher_names.values())
    id_to_active_name = {idx: name for name, idx in active_ids.items()}

    marker_dir = args.output / ".pseudo_done"
    marker_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, Path]] = []
    for split in ("train", "val"):
        img_dir = args.output / "images" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            if blocked_pseudo_classes_for_stem(img_path.stem, teacher_class_set) is None:
                continue
            if not (marker_dir / f"{split}_{img_path.stem}").exists():
                candidates.append((split, img_path))

    if not candidates:
        print("Pseudo-labeling already completed for all eligible train/val images.")
        return

    print(f"\n=== Running {len(teacher_names)}-class teacher pseudo-labeling on {len(candidates)} train/val frames ===")
    device = default_device()
    car_id = active_ids.get("car", 1)
    heavy_vehicle_ids = {name: active_ids[name] for name in ("truck", "bus") if name in active_ids}

    added_counts: Counter = Counter()
    upgraded_vehicles = 0

    for start in range(0, len(candidates), args.pseudo_batch):
        batch = candidates[start : start + args.pseudo_batch]
        results = model.predict(
            [str(p) for _, p in batch],
            imgsz=args.pseudo_imgsz,
            conf=0.50,
            iou=0.50,
            device=device,
            verbose=False,
        )
        for (split, img_path), res in zip(batch, results):
            lbl_path = args.output / "labels" / split / f"{img_path.stem}.txt"
            ign_path = args.output / "ignore" / split / f"{img_path.stem}.txt"
            gt_boxes = _read_yolo_boxes(lbl_path)
            ig_boxes = _read_yolo_boxes(ign_path)
            stem = img_path.stem
            is_fp = stem.startswith("FP_")
            is_ext = stem.startswith(("EXT_", "EXTW_", "EXT3_", "EXT4_"))
            is_bbox = stem.startswith("Bbox_")
            present_gt_names = {id_to_active_name[c] for c, *_ in gt_boxes if c in id_to_active_name}
            blocked_classes = blocked_pseudo_classes_for_stem(stem, teacher_class_set, present_gt_names) or set()

            updated_gt = list(gt_boxes)
            extra_lines: list[str] = []

            if res.boxes is not None and len(res.boxes):
                for cls_tensor, conf_tensor, xyxyn_tensor in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxyn.tolist()):
                    cls_name = teacher_names[int(cls_tensor)]
                    if cls_name not in active_ids:
                        continue
                    conf = float(conf_tensor)
                    pred_box = tuple(float(v) for v in xyxyn_tensor)
                    if _box_area(pred_box) < 0.003:
                        continue

                    # Dataset 159 labels trucks and buses as "car": refine when the teacher is confident.
                    if is_fp and cls_name in heavy_vehicle_ids and conf >= 0.55:
                        best_idx = None
                        best_overlap = 0.60
                        for idx_gt, (gt_cls, *gt_coords) in enumerate(updated_gt):
                            if gt_cls == car_id:
                                score = _iou(pred_box, tuple(gt_coords))
                                if score >= best_overlap:
                                    best_overlap = score
                                    best_idx = idx_gt
                        if best_idx is not None:
                            _, gx1, gy1, gx2, gy2 = updated_gt[best_idx]
                            updated_gt[best_idx] = (heavy_vehicle_ids[cls_name], gx1, gy1, gx2, gy2)
                            upgraded_vehicles += 1
                            continue

                    if cls_name in blocked_classes:
                        continue

                    if is_bbox:
                        min_conf = 0.68
                    elif is_ext:
                        min_conf = 0.72 if cls_name in WEAK_PSEUDO_CLASSES else 0.58
                    else:
                        min_conf = 0.70 if cls_name in WEAK_PSEUDO_CLASSES else 0.50

                    if conf < min_conf:
                        continue
                    surface_portal_ids = {active_ids[c] for c in SURFACE_OR_PORTAL_CLASSES if c in active_ids}
                    if cls_name in SURFACE_OR_PORTAL_CLASSES:
                        # Crosswalks, stairs, and doors legitimately contain pedestrians/vehicles; only block duplicate surface/portal boxes.
                        if any(b[0] in surface_portal_ids and _overlaps(pred_box, tuple(b[1:])) for b in updated_gt):
                            continue
                    else:
                        if any(b[0] not in surface_portal_ids and _overlaps(pred_box, tuple(b[1:])) for b in updated_gt):
                            continue
                    if any(_overlaps(pred_box, tuple(b[1:])) for b in ig_boxes):
                        continue

                    target_id = active_ids[cls_name]
                    updated_gt.append((target_id, *pred_box))
                    extra_lines.append(_format_yolo_box(target_id, *pred_box))
                    added_counts[cls_name] += 1

            if extra_lines or updated_gt != gt_boxes:
                lines = [_format_yolo_box(c, x1, y1, x2, y2) for c, x1, y1, x2, y2 in updated_gt]
                lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            (marker_dir / f"{split}_{img_path.stem}").touch()

        done_now = min(start + args.pseudo_batch, len(candidates))
        if done_now % 2000 < args.pseudo_batch or done_now == len(candidates):
            print(f"Pseudo-labeled {done_now}/{len(candidates)} frames...")

    print(f"Pseudo-labeling done: added {sum(added_counts.values())} missing boxes, refined {upgraded_vehicles} truck/bus labels.")


def apply_nav_specialist_pseudo_labels(args: argparse.Namespace, active_ids: dict[str, int]) -> set[str]:
    """Back-fill high-confidence `crosswalk`, `door`, and `stairs` onto non-EXT4 train/val frames.

    Returns `excluded_neg_stems`: empty-label `NEG_*` / `IN_*` indoor stems where the specialist detected
    a probable unlabeled door/stair (`0.35 <= conf < 0.65`), which should be omitted from `train_balanced.txt`
    so unlabeled background bedroom doors never act as false-negative suppression gradients.
    """

    spec_path = getattr(args, "nav_specialist_teacher", None)
    if not spec_path:
        return set()
    spec_path = Path(spec_path)
    if not spec_path.exists():
        print(f"[!] Navigation specialist checkpoint not found at {spec_path}; skipping nav back-fill.")
        return set()

    nav_target_ids = {c: active_ids[c] for c in NAV_V4_CLASSES if c in active_ids}
    if not nav_target_ids:
        return set()

    cache_file = args.output / ".nav_v4_specialist_pseudo.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        excl = set(cached.get("excluded_neg_stems", []))
        print(
            f"Loaded cached nav-v4 specialist back-fill ({cache_file.name}): "
            f"added={cached.get('added', {})}, excluded_neg_stems={len(excl)}"
        )
        return excl

    from ultralytics import YOLO
    from vision.device import default_device

    model = YOLO(str(spec_path))
    device = default_device()
    surface_portal_ids = set(nav_target_ids.values())
    excluded_neg_stems: set[str] = set()
    added_counts: Counter = Counter()

    candidates: list[tuple[str, Path]] = []
    for split in ("train", "val"):
        img_dir = args.output / "images" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            # EXT4_* frames already carry human ground-truth annotations for crosswalk/door/stairs.
            if img_path.stem.startswith("EXT4_"):
                continue
            candidates.append((split, img_path))

    if not candidates:
        return set()

    print(f"\n=== Running 34-class nav specialist back-fill on {len(candidates)} non-EXT4 train/val frames ===")
    batch_sz = max(8, int(getattr(args, "pseudo_batch", 48)))
    for start in range(0, len(candidates), batch_sz):
        batch = candidates[start : start + batch_sz]
        results = model.predict(
            [str(p) for _, p in batch],
            imgsz=getattr(args, "pseudo_imgsz", 960),
            conf=0.35,
            iou=0.50,
            device=device,
            verbose=False,
        )
        for (split, img_path), res in zip(batch, results):
            stem = img_path.stem
            lbl_path = args.output / "labels" / split / f"{stem}.txt"
            ign_path = args.output / "ignore" / split / f"{stem}.txt"
            gt_boxes = _read_yolo_boxes(lbl_path)
            ig_boxes = _read_yolo_boxes(ign_path)
            is_empty_neg = (not gt_boxes) and stem.startswith(("NEG_", "IN_"))
            is_indoor_only = stem.startswith(("NEG_", "IN_"))

            updated_gt = list(gt_boxes)
            saw_uncertain_nav_on_neg = False

            if res.boxes is not None and len(res.boxes):
                for cls_t, conf_t, xyxyn_t in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxyn.tolist()):
                    cname = model.names.get(int(cls_t))
                    if cname not in nav_target_ids:
                        continue
                    # Never pseudo-label outdoor `crosswalk` onto indoor-only `NEG_` / `IN_` rooms.
                    if is_indoor_only and cname == "crosswalk":
                        continue
                    conf = float(conf_t)
                    pred_box = tuple(float(v) for v in xyxyn_t)
                    if _box_area(pred_box) < 0.008:
                        continue

                    min_accept = 0.66 if is_indoor_only else 0.62
                    if conf < min_accept:
                        if is_empty_neg and split == "train" and cname in {"door", "stairs"}:
                            saw_uncertain_nav_on_neg = True
                        continue

                    if any(b[0] in surface_portal_ids and _overlaps(pred_box, tuple(b[1:])) for b in updated_gt):
                        continue
                    if any(_overlaps(pred_box, tuple(b[1:])) for b in ig_boxes):
                        continue

                    updated_gt.append((nav_target_ids[cname], *pred_box))
                    added_counts[cname] += 1

            if updated_gt != gt_boxes:
                lines = [_format_yolo_box(c, x1, y1, x2, y2) for c, x1, y1, x2, y2 in updated_gt]
                lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            elif saw_uncertain_nav_on_neg:
                excluded_neg_stems.add(stem)

        done_now = min(start + batch_sz, len(candidates))
        if done_now % 2500 < batch_sz or done_now == len(candidates):
            print(
                f"  Nav specialist scanned {done_now}/{len(candidates)} frames "
                f"(added={dict(added_counts)}, excluded_neg={len(excluded_neg_stems)})...",
                flush=True,
            )

    cache_file.write_text(
        json.dumps({"added": dict(added_counts), "excluded_neg_stems": sorted(excluded_neg_stems)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Nav specialist back-fill complete: added={dict(added_counts)}, excluded_neg_stems={len(excluded_neg_stems)}")
    return excluded_neg_stems


def parse_boost_classes(entries: list[str], class_ids: dict[str, int]) -> dict[int, float]:
    """Parse repeatable `CLASS=FACTOR` strings into `{class_id: min_repeat_factor}`."""

    boosts: dict[int, float] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"Invalid --boost-class {raw!r}; expected CLASS=FACTOR.")
        cname, val_str = raw.split("=", 1)
        cname = cname.strip()
        if cname not in class_ids:
            raise ValueError(f"Unknown class {cname!r} in --boost-class {raw!r}.")
        factor = float(val_str.strip())
        if factor < 1.0:
            raise ValueError(f"--boost-class factor must be >= 1.0, got {factor} for {cname!r}.")
        boosts[class_ids[cname]] = max(boosts.get(class_ids[cname], 1.0), factor)
    return boosts


def mine_hard_training_frames(args: argparse.Namespace, active_ids: dict[str, int]) -> tuple[set[str], set[str]]:
    """Mine hard false-negative and hard false-positive stems strictly inside `images/train` (zero test leakage)."""

    weights_path = getattr(args, "hard_mine_weights", None)
    if not weights_path:
        return set(), set()
    if not Path(weights_path).exists():
        print(f"[!] Hard-mining checkpoint not found at {weights_path}; skipping hard-example mining.")
        return set(), set()

    cache_tag = Path(weights_path).parent.parent.name or Path(weights_path).stem
    cache_file = args.output / f".hard_mined_{cache_tag}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        fn_set = set(cached.get("hard_fn", []))
        fp_set = set(cached.get("hard_fp", []))
        print(f"Loaded cached train hard-mining results ({cache_file.name}): hard_fn={len(fn_set)}, hard_fp={len(fp_set)}")
        return fn_set, fp_set

    from ultralytics import YOLO
    from vision.device import default_device

    train_dir = args.output / "images" / "train"
    if not train_dir.exists():
        return set(), set()

    weak_ids = {active_ids[c] for c in WEAK_HARD_MINE_CLASSES if c in active_ids}
    fp_watch_ids = {active_ids[c] for c in EXHAUSTIVE_HARD_FP_CLASSES if c in active_ids}
    candidates: list[tuple[Path, list[tuple[int, float, float, float, float]], bool, bool]] = []
    for img_path in sorted(train_dir.glob("*.jpg")):
        stem = img_path.stem
        lbl_path = args.output / "labels" / "train" / f"{stem}.txt"
        gt_boxes = _read_yolo_boxes(lbl_path)
        is_exhaustive_indoor_or_coco = stem.startswith(("IN_", "EXT_COCO_", "EXTW_COCO_", "EXT3_COCO_"))
        if not gt_boxes and stem.startswith(("IN_", "NEG_")):
            candidates.append((img_path, [], True, False))
        elif is_exhaustive_indoor_or_coco or any(
            c in weak_ids and _box_area((x1, y1, x2, y2)) >= 0.003 for c, x1, y1, x2, y2 in gt_boxes
        ):
            candidates.append((img_path, gt_boxes, False, is_exhaustive_indoor_or_coco))

    if not candidates:
        return set(), set()

    print(f"\n=== Mining hard FN/FP training frames across {len(candidates)} train images using {weights_path} ===")
    model = YOLO(str(weights_path))
    device = default_device()
    hard_fn: set[str] = set()
    hard_fp: set[str] = set()
    batch_sz = max(8, int(getattr(args, "pseudo_batch", 48)))

    for start in range(0, len(candidates), batch_sz):
        batch = candidates[start : start + batch_sz]
        results = model.predict(
            [str(item[0]) for item in batch],
            imgsz=getattr(args, "pseudo_imgsz", 960),
            conf=0.28,
            iou=0.50,
            device=device,
            verbose=False,
        )
        for (img_path, gt_boxes, is_empty_neg, check_exhaustive_fp), res in zip(batch, results):
            preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
            if res.boxes is not None and len(res.boxes):
                for cls_t, conf_t, xyxyn_t in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxyn.tolist()):
                    cname = model.names.get(int(cls_t))
                    if cname in active_ids:
                        preds.append((active_ids[cname], float(conf_t), tuple(float(v) for v in xyxyn_t)))

            if is_empty_neg:
                # MS COCO (`NEG_COCO_*`) did not annotate `door` or `stairs`, so never punish those two on empty COCO rooms.
                unlabeled_room_portal_ids = {active_ids[c] for c in ("door", "stairs") if c in active_ids}
                if any(conf >= 0.30 and cid not in unlabeled_room_portal_ids for cid, conf, _b in preds):
                    hard_fp.add(img_path.stem)
                continue

            if check_exhaustive_fp:
                present_cids = {cid for cid, *_ in gt_boxes}
                ign_boxes = _read_yolo_boxes(args.output / "ignore" / "train" / f"{img_path.stem}.txt")
                for pcid, pconf, pbox in preds:
                    if pcid in fp_watch_ids and pcid not in present_cids and pconf >= 0.30:
                        if not any(_overlaps(pbox, tuple(ib[1:])) for ib in ign_boxes):
                            hard_fp.add(img_path.stem)
                            break

            for gt_cid, gx1, gy1, gx2, gy2 in gt_boxes:
                if gt_cid not in weak_ids or _box_area((gx1, gy1, gx2, gy2)) < 0.003:
                    continue
                gt_box = (gx1, gy1, gx2, gy2)
                matched = any(pcid == gt_cid and _iou(pbox, gt_box) >= 0.50 for pcid, _pconf, pbox in preds)
                if not matched:
                    hard_fn.add(img_path.stem)
                    break

        done = min(start + batch_sz, len(candidates))
        if done % 2500 < batch_sz or done == len(candidates):
            print(f"  Hard-mined {done}/{len(candidates)} train frames (fn={len(hard_fn)}, fp={len(hard_fp)})...")

    cache_file.write_text(
        json.dumps({"hard_fn": sorted(hard_fn), "hard_fp": sorted(hard_fp)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved train hard-mining cache -> {cache_file} (hard_fn={len(hard_fn)}, hard_fp={len(hard_fp)})")
    return hard_fn, hard_fp


def write_lists_and_configs(
    args: argparse.Namespace,
    active_classes: list[str],
    norm_map: dict[str, str],
    excluded_neg_stems: set[str] | None = None,
) -> None:
    names = dict(enumerate(active_classes))
    class_ids = {name: idx for idx, name in names.items()}
    boost_floors = parse_boost_classes(getattr(args, "boost_class", []) or [], class_ids)
    indoor_pos_repeat = max(1.0, float(getattr(args, "indoor_pos_repeat", 1.0)))
    excluded_negs = excluded_neg_stems or set()
    hard_fn_stems, hard_fp_stems = mine_hard_training_frames(args, class_ids)

    train_dir = args.output / "images" / "train"
    val_dir = args.output / "images" / "val"
    train_imgs = sorted(p for p in train_dir.glob("*.jpg")) if train_dir.exists() else []
    val_imgs = sorted(p for p in val_dir.glob("*.jpg")) if val_dir.exists() else []
    if not train_imgs:
        raise SystemExit(f"No training images found in {train_dir}")

    classes_by_img: dict[Path, set[int]] = {}
    images_per_class: Counter = Counter()
    for img_path in train_imgs:
        lbl_path = args.output / "labels" / "train" / f"{img_path.stem}.txt"
        present = {
            int(line.split()[0])
            for line in (lbl_path.read_text(encoding="utf-8").splitlines() if lbl_path.exists() else [])
            if line.strip()
        }
        classes_by_img[img_path] = present
        images_per_class.update(present)

    total = len(train_imgs)
    class_factor = {
        c: min(
            args.max_repeat,
            max(1.0, boost_floors.get(c, 1.0), math.sqrt(args.repeat_threshold / (count / total))),
        )
        for c, count in images_per_class.items()
        if count > 0
    }

    rng = random.Random(args.seed)
    balanced_lines: list[str] = []
    balanced_counts: Counter = Counter()
    for img_path, present in classes_by_img.items():
        stem = img_path.stem
        if present:
            factor = max((class_factor.get(c, 1.0) for c in present), default=1.0)
            if stem.startswith("IN_"):
                factor = min(args.max_repeat, max(factor, indoor_pos_repeat))
            if stem in hard_fn_stems:
                factor = min(args.max_repeat, factor * 1.75)
            if stem in hard_fp_stems:
                factor = min(args.max_repeat, factor * 1.65)
        elif stem.startswith(("IN_", "NEG_")):
            if stem in excluded_negs:
                continue
            factor = max(1.0, args.neg_repeat)
            if stem in hard_fp_stems:
                factor = min(args.max_repeat, factor * 2.25)
        else:
            factor = 1.0
        repeats = int(factor) + (1 if rng.random() < factor - int(factor) else 0)
        balanced_lines.extend([f"./images/train/{img_path.name}"] * repeats)
        for c in present:
            balanced_counts[c] += repeats

    (args.output / "train_balanced.txt").write_text("\n".join(balanced_lines) + "\n", encoding="utf-8")

    val_sample = sorted(
        random.Random(args.seed).sample([p.name for p in val_imgs], min(args.val_images, len(val_imgs)))
    )
    (args.output / "val_subset.txt").write_text(
        "".join(f"./images/val/{name}\n" for name in val_sample),
        encoding="utf-8",
    )

    finetune_cfg = {
        "train": "train_balanced.txt",
        "val": "val_subset.txt",
        "test": "images/test",
        "names": names,
    }
    (args.output / "data_finetune.yaml").write_text(
        yaml.safe_dump(finetune_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    # Sidewalk-only 28-class evaluation config (does not penalize new-class predictions on 28-class test set).
    sidewalk_test_cfg = {
        "test": "images/test",
        "names": dict(enumerate(BASE_CLASSES)),
    }
    (args.output / "data_sidewalk_test.yaml").write_text(
        yaml.safe_dump(sidewalk_test_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    # First-person Validation evaluation config (scores mapped sidewalk classes + new hazard classes).
    fp_scored = sorted(
        ({target for target in norm_map.values() if target in class_ids} | {"car", "truck", "bus"}),
        key=class_ids.get,
    )
    fp_test_cfg = {
        "fp_test": "images/fp_test",
        "names": names,
        "scored": fp_scored,
        "merge": [["car", "truck", "bus"]],
    }
    (args.output / "data_fp_test.yaml").write_text(
        yaml.safe_dump(fp_test_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    indoor_test_dir = args.output / "images" / "indoor_test"
    indoor_cnt = len(list(indoor_test_dir.glob("*.jpg"))) if indoor_test_dir.exists() else 0
    if indoor_cnt > 0:
        indoor_scored = [
            c for c in (
                "person", "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
                "traffic_light", "traffic_sign", "pole", "bollard", "bench", "tree_trunk",
                "movable_signage", "potted_plant", "stop", "table", "barricade", "chair",
                "carrier", "dog", "traffic_cone", "trash", "trash_bin",
            )
            if c in class_ids
        ]
        indoor_cfg = {
            "indoor_test": "images/indoor_test",
            "names": names,
            "scored": indoor_scored,
        }
        (args.output / "data_indoor_test.yaml").write_text(
            yaml.safe_dump(indoor_cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    ext_test_dir = args.output / "images" / "ext_test"
    ext_cnt = len(list(ext_test_dir.glob("*.jpg"))) if ext_test_dir.exists() else 0
    if ext_cnt > 0:
        filtered_prefix_map = {
            pfx: [c for c in cls_list if c in class_ids]
            for pfx, cls_list in EXT_TEST_SCORED_BY_PREFIX.items()
        }
        union_ext_scored = sorted(
            {c for cls_list in filtered_prefix_map.values() for c in cls_list},
            key=class_ids.get,
        )
        ext_cfg = {
            "ext_test": "images/ext_test",
            "names": names,
            "scored": union_ext_scored,
            "scored_by_prefix": filtered_prefix_map,
        }
        (args.output / "data_ext_test.yaml").write_text(
            yaml.safe_dump(ext_cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    nav_test_dir = args.output / "images" / "nav_test"
    nav_cnt = len(list(nav_test_dir.glob("*.jpg"))) if nav_test_dir.exists() else 0
    if nav_cnt > 0:
        filtered_nav_prefix = {
            pfx: [c for c in cls_list if c in class_ids]
            for pfx, cls_list in NAV_TEST_SCORED_BY_PREFIX.items()
        }
        union_nav_scored = sorted(
            {c for cls_list in filtered_nav_prefix.values() for c in cls_list},
            key=class_ids.get,
        )
        nav_cfg = {
            "nav_test": "images/nav_test",
            "names": names,
            "scored": union_nav_scored,
            "scored_by_prefix": filtered_nav_prefix,
        }
        (args.output / "data_nav_test.yaml").write_text(
            yaml.safe_dump(nav_cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    neg_train = sum(1 for p, s in classes_by_img.items() if not s and p.stem not in excluded_negs)
    in_train = sum(1 for p in classes_by_img if p.stem.startswith(("IN_", "NEG_")) and p.stem not in excluded_negs)
    ext_train = sum(1 for p in classes_by_img if p.stem.startswith(("EXT_", "EXTW_", "EXT3_", "EXT4_")))
    extw_train = sum(1 for p in classes_by_img if p.stem.startswith("EXTW_"))
    ext3_train = sum(1 for p in classes_by_img if p.stem.startswith("EXT3_"))
    ext4_train = sum(1 for p in classes_by_img if p.stem.startswith("EXT4_"))
    print(f"\n=== Dataset Summary ({args.output}) ===")
    print(
        f"Unique train: {len(train_imgs)} (external multi-domain: {ext_train} "
        f"[weak-v2: {extw_train}, night-indoor-v3: {ext3_train}, nav-v4: {ext4_train}], "
        f"empty-label background: {neg_train}, indoor/hard-neg: {in_train}, "
        f"hard_fn={len(hard_fn_stems)}, hard_fp={len(hard_fp_stems)}) -> balanced epoch entries: {len(balanced_lines)}"
    )
    print(f"Unique val:   {len(val_imgs)} -> val_subset.txt: {len(val_sample)}")
    test_cnt = len(list((args.output / "images" / "test").glob("*.jpg"))) if (args.output / "images" / "test").exists() else 0
    fp_cnt = len(list((args.output / "images" / "fp_test").glob("*.jpg"))) if (args.output / "images" / "fp_test").exists() else 0
    print(
        f"Held-out sidewalk test: {test_cnt} | First-person test: {fp_cnt} | "
        f"Indoor test: {indoor_cnt} | External multi-domain test: {ext_cnt} | Navigation v4 test: {nav_cnt}"
    )
    print(f"\n{'id':<4}{'class':<26}{'train_imgs':>12}{'repeat':>8}{'epoch_entries':>15}")
    for cid, cname in names.items():
        cnt = images_per_class[cid]
        rep = class_factor.get(cid, 1.0) if cnt else 0.0
        print(f"{cid:<4}{cname:<26}{cnt:>12}{rep:>8.1f}{balanced_counts[cid]:>15}")


def save_cache_tar(dataset_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name(tar_path.name + ".partial")
    print(f"\nSaving ready dataset archive to {tar_path} ...")
    with tarfile.open(partial, "w") as tar:
        for item in sorted(dataset_dir.iterdir()):
            if item.name.startswith("."):
                continue
            tar.add(item, arcname=f"{dataset_dir.name}/{item.name}")
    partial.replace(tar_path)
    print(f"Cached dataset ({tar_path.stat().st_size / aihub.GIB:.2f} GiB) -> {tar_path}")


def restore_cache_tar(dataset_dir: Path, tar_path: Path) -> bool:
    if not tar_path.exists():
        return False
    if (dataset_dir / "data_finetune.yaml").exists():
        print(f"Dataset already unpacked at {dataset_dir}.")
        return True
    print(f"Restoring cached dataset from {tar_path} -> {dataset_dir.parent} ...")
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(dataset_dir.parent)
    print(f"Restored {dataset_dir} from cache.")
    return True


def main() -> None:
    args = parse_args()
    if args.no_new_classes:
        active_classes = BASE_CLASSES
    elif getattr(args, "include_nav_v4", False):
        active_classes = ALL_34_CLASSES
    else:
        active_classes = ALL_CLASSES
    active_ids = {name: idx for idx, name in enumerate(active_classes)}
    norm_map = build_fp_category_map(args.extra_map, include_new_classes=not args.no_new_classes)

    if args.finalize_only:
        if args.cache_tar and args.cache_tar.exists() and not (args.output / "images" / "train").exists():
            restore_cache_tar(args.output, args.cache_tar)
        if not args.skip_pseudo:
            pseudo_label_frames(args, active_ids)
        excluded_negs = apply_nav_specialist_pseudo_labels(args, active_ids)
        write_lists_and_configs(args, active_classes, norm_map, excluded_neg_stems=excluded_negs)
        return

    if not args.inspect_only and args.cache_tar and restore_cache_tar(args.output, args.cache_tar):
        if not args.skip_pseudo:
            pseudo_label_frames(args, active_ids)
        excluded_negs = apply_nav_specialist_pseudo_labels(args, active_ids)
        if not args.skip_pseudo or excluded_negs:
            write_lists_and_configs(args, active_classes, norm_map, excluded_neg_stems=excluded_negs)
        return

    api_key = get_api_key()
    if args.inspect_only:
        stream_first_person(args, api_key, norm_map, active_ids)
        return

    stream_sidewalk_shards(args, api_key, active_ids)
    stream_first_person(args, api_key, norm_map, active_ids)
    if not args.skip_pseudo:
        pseudo_label_frames(args, active_ids)
    write_lists_and_configs(args, active_classes, norm_map)

    # Clean up temporary download work markers once the full dataset is ready.
    shutil.rmtree(args.work, ignore_errors=True)
    if args.cache_tar:
        save_cache_tar(args.output, args.cache_tar)


if __name__ == "__main__":
    main()
