"""Harvest diverse external open datasets into Gilnun's 31-class YOLO format (`train`, `val`, `ext_test`).

Brings in 6 real-world, open-licensed datasets beyond AI Hub so the sidewalk detector generalizes across
nighttime, rain/fog/glare, low-light alleys, diverse smartphone/vehicle camera ISPs, and rare hazards:
1. `EXT_BDD_*`  — BDD100K (`dgural/bdd100k`, BSD): night, dawn/dusk, rainy, snowy, and foggy urban streets.
2. `EXT_EXD_*`  — ExDark (`SatwikKambham/ex-dark`, BSD-3-Clause): 10 low-light / dark / backlight scenes.
3. `EXT_AVN_*`  — nuScenes + Argoverse 2 (`Aryan006/cone-distance-v1`): scene-split street `traffic_cone`
                  and construction `barricade` (`barrier`) + `traffic_sign` (`stop_sign`).
4. `EXT_TACO_*` — TACO (`RandyHuynh5815/TACO-Waste-Recognition`, CC-BY 4.0): outdoor sidewalk/street `trash`.
5. `EXT_OID_*`  — Google Open Images V6/V7 (CC-BY 4.0): real consumer photos of rare sidewalk hazards
                  (`wheelchair`, `trash_bin`, `scooter`, `carrier`, `fire_hydrant`, `parking_meter`,
                  `bench`, `potted_plant`, `dog`, `bicycle`, `traffic_light`, `traffic_sign`).
6. `EXT_COCO_*` — MS COCO 2017 Positive Multi-Camera Hazards (CC-BY 4.0, disjoint from `NEG_COCO_*`):
                  exhaustive 16-class street/indoor furniture & rare hazards (`fire_hydrant`,
                  `parking_meter`, `bench`, `dog`, `bicycle`, `motorcycle`, `potted_plant`, `carrier`, etc.).

Every landscape image also yields a target-guided 9:16 upright portrait crop (`*_PRT.jpg`) centered on a
priority sidewalk hazard so wide 16:9 street frames match the iPhone's 9:16 portrait camera geometry,
and `ext_test` frames are saved directly in 9:16 portrait view (`720x1280` max) for leak-free evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_colab_finetune as pcf  # noqa: E402


CLASS_TO_ID: dict[str, int] = dict(pcf.CLASS_TO_ID)

# Exhaustively annotated classes per external dataset prefix (used both for `data_ext_test.yaml`
# `scored_by_prefix` and for selective teacher pseudo-labeling in `prepare_colab_finetune.py`).
EXT_SCORED_BY_PREFIX: dict[str, list[str]] = {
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

BDD_LABEL_MAP: dict[str, str | None] = {
    "person": "person",
    "pedestrian": "person",
    "rider": "person",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
    "train": None,
}

EXDARK_LABEL_MAP: dict[str, str | None] = {
    "people": "person",
    "person": "person",
    "car": "car",
    "bus": "bus",
    "bicycle": "bicycle",
    "motorbike": "motorcycle",
    "motorcycle": "motorcycle",
    "dog": "dog",
    "chair": "chair",
    "table": "table",
    "cat": None,
    "bottle": None,
    "cup": None,
    "boat": None,
}

AVN_ID_MAP: dict[int, str | None] = {
    0: "traffic_cone",  # cone
    1: "barricade",     # barrier
    2: None,            # construction barrel -> ignore
    3: "traffic_sign",  # stop_sign (road octagon sign, NOT Korean bus stop)
}

OID_MID_TO_CLASS: dict[str, str] = {
    "/m/0qmmr": "wheelchair",
    "/m/0bjyj5": "trash_bin",       # Waste container
    "/m/076bq": "scooter",          # Segway / personal transporter
    "/m/018p4k": "carrier",         # Cart
    "/m/01s55n": "carrier",         # Suitcase
    "/m/01pns0": "fire_hydrant",
    "/m/015qbp": "parking_meter",
    "/m/0cvnqh": "bench",
    "/m/0fm3zh": "potted_plant",    # Flowerpot
    "/m/03fp41": "potted_plant",    # Houseplant
    "/m/0bt9lr": "dog",
    "/m/0199g": "bicycle",
    "/m/015qff": "traffic_light",
    "/m/01mqdt": "traffic_sign",
    "/m/02pv19": "traffic_sign",    # Stop sign -> traffic_sign
    # Co-occurring context classes in Open Images (converted when present on selected rare-hazard frames):
    "/m/01g317": "person",
    "/m/0k4j": "car",
    "/m/07r04": "truck",
    "/m/01bjv": "bus",
    "/m/04_sv": "motorcycle",
    "/m/01mzpv": "chair",
    "/m/04bcr3": "table",
    "/m/0h8n5zk": "table",          # Kitchen & dining room table
}

OID_TRAIN_QUOTAS: dict[str, int] = {
    "wheelchair": 550,
    "trash_bin": 500,
    "scooter": 220,
    "carrier": 360,
    "fire_hydrant": 300,
    "parking_meter": 240,
    "bench": 260,
    "potted_plant": 260,
    "dog": 220,
    "bicycle": 220,
    "traffic_light": 180,
    "traffic_sign": 180,
}

COCO_NAME_TO_CLASS: dict[str, str] = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "traffic light": "traffic_light",
    "fire hydrant": "fire_hydrant",
    "stop sign": "traffic_sign",    # Road stop sign -> traffic_sign (NOT Korean bus stop `stop`)
    "parking meter": "parking_meter",
    "bench": "bench",
    "dog": "dog",
    "suitcase": "carrier",
    "chair": "chair",
    "potted plant": "potted_plant",
    "dining table": "table",
}

COCO_RARE_QUOTAS: dict[str, int] = {
    "fire_hydrant": 320,
    "parking_meter": 260,
    "bench": 300,
    "carrier": 240,
    "potted_plant": 240,
    "dog": 220,
    "bicycle": 220,
    "motorcycle": 200,
    "traffic_sign": 220,
    "traffic_light": 180,
    "bus": 160,
    "truck": 160,
}

PORTRAIT_ANCHOR_PRIORITY: dict[str, int] = {
    "crosswalk": 106,
    "stairs": 106,
    "door": 105,
    "wheelchair": 100,
    "stroller": 100,
    "traffic_cone": 98,
    "trash": 98,
    "trash_bin": 96,
    "scooter": 95,
    "barricade": 94,
    "bollard": 92,
    "fire_hydrant": 90,
    "parking_meter": 90,
    "carrier": 88,
    "bench": 86,
    "potted_plant": 84,
    "dog": 84,
    "bicycle": 82,
    "motorcycle": 80,
    "traffic_light": 78,
    "traffic_sign": 75,
    "person": 70,
    "bus": 65,
    "truck": 65,
    "chair": 60,
    "table": 60,
    "car": 40,
}


def deterministic_hash_float(key: str) -> float:
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def ensure_split_dirs(dataset_dir: Path) -> None:
    for split in ("train", "val", "ext_test"):
        for kind in ("images", "labels", "ignore"):
            (dataset_dir / kind / split).mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt + 1 == retries:
                return None
    return None


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    partial = dest.with_name(dest.name + ".partial")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, partial.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
    partial.replace(dest)
    return dest


def decode_image_matching_dims(
    raw_bytes: bytes,
    expected_w: int | None = None,
    expected_h: int | None = None,
) -> np.ndarray | None:
    """Decode JPEG/PNG bytes while aligning EXIF rotation with annotation `(expected_w, expected_h)`."""

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if expected_w and expected_h:
        h, w = img.shape[:2]
        if (w, h) != (expected_w, expected_h) and (h, w) == (expected_w, expected_h):
            raw_oriented = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if raw_oriented is not None and (raw_oriented.shape[1], raw_oriented.shape[0]) == (expected_w, expected_h):
                return raw_oriented
    return img


def format_yolo_line(cid: int, x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> str:
    cx = max(0.0, min(1.0, (x1 + x2) / (2.0 * width)))
    cy = max(0.0, min(1.0, (y1 + y2) / (2.0 * height)))
    bw = max(0.0, min(1.0, (x2 - x1) / float(width)))
    bh = max(0.0, min(1.0, (y2 - y1) / float(height)))
    return f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def compute_target_portrait_window(
    width: int,
    height: int,
    boxes: list[tuple[int | None, float, float, float, float]],
    jitter_key: str,
) -> tuple[int, int]:
    """Choose `[left, right)` of a `9:16` portrait crop centered on the highest-priority target box."""

    crop_w = max(32, min(width, round(height * 9 / 16)))
    if crop_w >= width:
        return 0, width

    id_to_name = {idx: name for name, idx in CLASS_TO_ID.items()}
    positive_boxes = [b for b in boxes if b[0] is not None]
    if not positive_boxes:
        left = (width - crop_w) // 2
        return left, left + crop_w

    anchor = max(
        positive_boxes,
        key=lambda b: (
            PORTRAIT_ANCHOR_PRIORITY.get(id_to_name.get(int(b[0]), ""), 50),
            (b[3] - b[1]) * (b[4] - b[2]),
        ),
    )
    anchor_cx = 0.5 * (anchor[1] + anchor[3])
    # Deterministic horizontal jitter within +-12% of crop width so objects aren't always dead-center.
    jitter = (deterministic_hash_float(f"prt:{jitter_key}") - 0.5) * 0.24 * crop_w
    left = int(round(anchor_cx + jitter - 0.5 * crop_w))
    left = max(0, min(width - crop_w, left))
    return left, left + crop_w


def crop_boxes_to_window(
    boxes: list[tuple[int | None, float, float, float, float]],
    left: int,
    right: int,
    height: int,
) -> tuple[list[str], list[str]]:
    """Project pixel `(cid | None, x1, y1, x2, y2)` boxes into `[left, right) x [0, height)`."""

    crop_w = right - left
    labels: list[str] = []
    ignored: list[str] = []
    for cid, bx1, by1, bx2, by2 in boxes:
        cx1 = max(float(left), bx1) - left
        cx2 = min(float(right), bx2) - left
        cy1 = max(0.0, by1)
        cy2 = min(float(height), by2)
        if cx2 - cx1 < 4.0 or cy2 - cy1 < 4.0:
            continue
        orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        vis_ratio = ((cx2 - cx1) * (cy2 - cy1)) / orig_area
        if cid is not None and vis_ratio >= 0.30:
            labels.append(format_yolo_line(cid, cx1, cy1, cx2, cy2, crop_w, height))
        else:
            ignored.append(format_yolo_line(-1, cx1, cy1, cx2, cy2, crop_w, height))
    return labels, ignored


def write_sample(
    dataset_dir: Path,
    img_bgr: np.ndarray,
    boxes: list[tuple[int | None, float, float, float, float]],
    split: str,
    stem: str,
    make_portrait: bool = True,
    quality: int = 88,
) -> int:
    """Write resized JPEG + YOLO labels/ignore files, plus a 9:16 portrait crop when requested.

    For `ext_test`, frames are saved directly in 9:16 portrait geometry (up to 1280px long side)
    centered on a target hazard so `vision/evaluate_app.py`'s 9:16 view evaluates real hazards
    without chopping off sidewalk edges of wide 16:9 driving cameras.
    """

    if img_bgr is None or img_bgr.size == 0:
        return 0
    height, width = img_bgr.shape[:2]
    if height < 32 or width < 32:
        return 0

    clipped_boxes: list[tuple[int | None, float, float, float, float]] = []
    for cid, x1, y1, x2, y2 in boxes:
        cx1 = max(0.0, min(float(width), float(x1)))
        cy1 = max(0.0, min(float(height), float(y1)))
        cx2 = max(0.0, min(float(width), float(x2)))
        cy2 = max(0.0, min(float(height), float(y2)))
        if cx2 - cx1 >= 4.0 and cy2 - cy1 >= 4.0:
            clipped_boxes.append((cid, cx1, cy1, cx2, cy2))

    if not any(cid is not None for cid, *_ in clipped_boxes):
        return 0

    def _save_one(view_img: np.ndarray, lbl_lines: list[str], ign_lines: list[str], out_stem: str, long_side: int) -> int:
        if not lbl_lines:
            return 0
        vh, vw = view_img.shape[:2]
        scale = long_side / float(max(vw, vh))
        if scale < 1.0:
            view_img = cv2.resize(
                view_img,
                (max(16, round(vw * scale)), max(16, round(vh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, enc = cv2.imencode(".jpg", view_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return 0
        (dataset_dir / "labels" / split / f"{out_stem}.txt").write_text(
            "\n".join(lbl_lines) + "\n", encoding="utf-8"
        )
        (dataset_dir / "ignore" / split / f"{out_stem}.txt").write_text(
            ("\n".join(ign_lines) + "\n") if ign_lines else "", encoding="utf-8"
        )
        img_out = dataset_dir / "images" / split / f"{out_stem}.jpg"
        tmp = img_out.with_name(img_out.name + ".tmp")
        tmp.write_bytes(enc.tobytes())
        tmp.replace(img_out)
        return 1

    if split in {"ext_test", "nav_test"}:
        if width > round(height * 9 / 16) + 4:
            left, right = compute_target_portrait_window(width, height, clipped_boxes, stem)
            prt_img = img_bgr[:, left:right]
            prt_lbls, prt_igns = crop_boxes_to_window(clipped_boxes, left, right, height)
            return _save_one(prt_img, prt_lbls, prt_igns, stem, long_side=1280)
        full_lbls, full_igns = crop_boxes_to_window(clipped_boxes, 0, width, height)
        return _save_one(img_bgr, full_lbls, full_igns, stem, long_side=1280)

    full_lbls, full_igns = crop_boxes_to_window(clipped_boxes, 0, width, height)
    written = _save_one(img_bgr, full_lbls, full_igns, stem, long_side=960)
    if make_portrait and width > round(height * 9 / 16) + 16:
        left, right = compute_target_portrait_window(width, height, clipped_boxes, stem)
        prt_img = img_bgr[:, left:right]
        prt_lbls, prt_igns = crop_boxes_to_window(clipped_boxes, left, right, height)
        if prt_lbls:
            written += _save_one(prt_img, prt_lbls, prt_igns, f"{stem}_PRT", long_side=960)
    return written


def _read_done_marker(dataset_dir: Path, name: str) -> dict | None:
    marker = dataset_dir / f".ext_{name}_done.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    return None


def _write_done_marker(dataset_dir: Path, name: str, stats: dict) -> None:
    marker = dataset_dir / f".ext_{name}_done.json"
    marker.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. BDD100K Adverse-Weather & Nighttime Urban Streets (`dgural/bdd100k`)
# ---------------------------------------------------------------------------
def harvest_bdd100k(dataset_dir: Path, work_dir: Path, max_samples: int = 2400, workers: int = 24) -> dict:
    cached = _read_done_marker(dataset_dir, "bdd100k")
    if cached:
        print(f"[SKIP] BDD100K already harvested: {cached}", flush=True)
        return cached

    print("\n=== [1/6] Harvesting BDD100K Night / Dawn-Dusk / Rainy-Foggy Urban Streets ===", flush=True)
    samples_path = download_file(
        "https://huggingface.co/datasets/dgural/bdd100k/resolve/main/samples.json",
        work_dir / "bdd100k_samples.json",
    )
    payload = json.loads(samples_path.read_text(encoding="utf-8"))
    candidates = []
    for sample in payload.get("samples", []):
        weather = (sample.get("weather") or {}).get("label", "")
        tod = (sample.get("timeofday") or {}).get("label", "")
        is_adverse_weather = weather in {"rainy", "snowy", "foggy"}
        is_low_light = tod in {"night", "dawn/dusk"}
        if not (is_adverse_weather or is_low_light):
            continue
        dets = ((sample.get("detections") or {}).get("detections")) or []
        has_vru = False
        has_target = False
        for d in dets:
            mapped = BDD_LABEL_MAP.get((d.get("label") or "").lower().strip())
            if mapped in CLASS_TO_ID:
                has_target = True
                if mapped in {"person", "bicycle", "motorcycle", "traffic_light"}:
                    has_vru = True
        if has_target:
            # Prioritize rainy/foggy/snowy + vulnerable road users (pedestrians/cyclists/signals) at night.
            priority = (2 if is_adverse_weather else 0) + (1 if is_low_light else 0) + (2 if has_vru else 0)
            candidates.append((priority, deterministic_hash_float(sample["filepath"]), sample))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = [item[2] for item in candidates[:max_samples]]
    rng = random.Random(42)
    rng.shuffle(chosen)

    n_test = min(250, max(50, len(chosen) // 10))
    n_val = min(180, max(40, len(chosen) // 13))

    def _fetch_bdd(idx_sample: tuple[int, dict]) -> tuple[str, int]:
        idx, sample = idx_sample
        rel_path = sample["filepath"]
        stem_id = Path(rel_path).stem
        split = "ext_test" if idx < n_test else ("val" if idx < n_test + n_val else "train")
        url = f"https://huggingface.co/datasets/dgural/bdd100k/resolve/main/{rel_path}"
        raw = fetch_bytes(url, timeout=25)
        if not raw:
            return split, 0
        meta = sample.get("metadata") or {}
        img = decode_image_matching_dims(raw, meta.get("width"), meta.get("height"))
        if img is None:
            return split, 0
        h, w = img.shape[:2]
        boxes: list[tuple[int | None, float, float, float, float]] = []
        for d in ((sample.get("detections") or {}).get("detections")) or []:
            bb = d.get("bounding_box")
            if not bb or len(bb) != 4:
                continue
            x1 = float(bb[0]) * w
            y1 = float(bb[1]) * h
            x2 = (float(bb[0]) + float(bb[2])) * w
            y2 = (float(bb[1]) + float(bb[3])) * h
            lbl = (d.get("label") or "").lower().strip()
            if lbl not in BDD_LABEL_MAP:
                boxes.append((None, x1, y1, x2, y2))
            else:
                target = BDD_LABEL_MAP[lbl]
                boxes.append((CLASS_TO_ID[target] if target else None, x1, y1, x2, y2))
        make_prt = split != "ext_test" and (deterministic_hash_float(f"bdd_prt:{stem_id}") < 0.55)
        cnt = write_sample(dataset_dir, img, boxes, split, f"EXT_BDD_{stem_id}", make_portrait=make_prt)
        return split, cnt

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_bdd, enumerate(chosen)):
            counts[sp] += cnt
    samples_path.unlink(missing_ok=True)
    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "bdd100k", stats)
    print(f"[DONE] BDD100K: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 2. ExDark Exclusively Dark Low-Light Dataset (`SatwikKambham/ex-dark`)
# ---------------------------------------------------------------------------
def harvest_exdark(dataset_dir: Path, work_dir: Path, max_samples: int = 2200) -> dict:
    cached = _read_done_marker(dataset_dir, "exdark")
    if cached:
        print(f"[SKIP] ExDark already harvested: {cached}", flush=True)
        return cached

    print("\n=== [2/6] Harvesting ExDark Exclusively Dark Low-Light Dataset ===", flush=True)
    ex_zip = download_file(
        "https://huggingface.co/datasets/SatwikKambham/ex-dark/resolve/main/ExDark.zip",
        work_dir / "ExDark.zip",
        timeout=300,
    )
    ex_extract = work_dir / "exdark_raw"
    shutil.rmtree(ex_extract, ignore_errors=True)
    with zipfile.ZipFile(ex_zip, "r") as zf:
        zf.extractall(ex_extract)

    meta_files = list(ex_extract.rglob("metadata.csv"))
    if not meta_files:
        raise RuntimeError("ExDark metadata.csv not found inside ExDark.zip")
    meta_csv = meta_files[0]
    ex_base = meta_csv.parent

    rows_by_file: dict[str, list[dict]] = defaultdict(list)
    with meta_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            fname = (row.get("file_name") or "").strip()
            if fname:
                rows_by_file[fname].append(row)

    valid_files = []
    for fname, rows in rows_by_file.items():
        if any(EXDARK_LABEL_MAP.get((r.get("class") or "").lower().strip()) in CLASS_TO_ID for r in rows):
            valid_files.append(fname)

    valid_files.sort(key=lambda fn: deterministic_hash_float(f"exdark:{fn}"))
    chosen = valid_files[:max_samples]
    n_test = min(200, max(40, len(chosen) // 10))
    n_val = min(150, max(30, len(chosen) // 14))

    counts: Counter = Counter()
    for idx, fname in enumerate(chosen):
        img_path = ex_base / fname
        if not img_path.exists():
            matches = list(ex_extract.rglob(Path(fname).name))
            if not matches:
                continue
            img_path = matches[0]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = rows_by_file[fname]
        boxes: list[tuple[int | None, float, float, float, float]] = []
        for r in rows:
            try:
                rx = float(r["x"])
                ry = float(r["y"])
                rw = float(r["w"])
                rh = float(r["h"])
            except (KeyError, TypeError, ValueError):
                continue
            if rw <= 0 or rh <= 0:
                continue
            # ExDark PMT boxes are pixel `[left, top, width, height]`; guard normalized fallback just in case.
            if max(rx, ry, rw, rh) <= 1.5:
                x1, y1, x2, y2 = rx * w, ry * h, (rx + rw) * w, (ry + rh) * h
            else:
                x1, y1, x2, y2 = rx, ry, rx + rw, ry + rh
            cls_raw = (r.get("class") or "").lower().strip()
            target = EXDARK_LABEL_MAP.get(cls_raw)
            boxes.append((CLASS_TO_ID[target] if target else None, x1, y1, x2, y2))

        split = "ext_test" if idx < n_test else ("val" if idx < n_test + n_val else "train")
        clean_stem = Path(fname).stem.replace(" ", "_")
        make_prt = split != "ext_test" and (deterministic_hash_float(f"exd_prt:{clean_stem}") < 0.50)
        counts[split] += write_sample(dataset_dir, img, boxes, split, f"EXT_EXD_{clean_stem}", make_portrait=make_prt)

    shutil.rmtree(ex_extract, ignore_errors=True)
    ex_zip.unlink(missing_ok=True)
    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "exdark", stats)
    print(f"[DONE] ExDark: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 3. nuScenes + Argoverse 2 Cones & Barricades (`Aryan006/cone-distance-v1`)
# ---------------------------------------------------------------------------
def _extract_avn_shard(
    tar_path: Path,
    dataset_dir: Path,
    split_assigner,
    max_keep: int,
) -> Counter:
    counts: Counter = Counter()
    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        lbl_names = [
            name for name in members
            if "/labels/" in name and name.endswith(".txt")
        ]
        lbl_names.sort(key=lambda n: deterministic_hash_float(f"avn:{n}"))

        kept_frames = 0
        for lbl_name in lbl_names:
            if kept_frames >= max_keep:
                break
            f_lbl = tf.extractfile(members[lbl_name])
            if f_lbl is None:
                continue
            raw_lines = f_lbl.read().decode("utf-8", errors="replace").splitlines()
            parsed_norm: list[tuple[int | None, float, float, float, float]] = []
            has_cone_or_barrier = False
            for line in raw_lines:
                parts = line.split()
                if len(parts) != 5:
                    continue
                src_cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                target = AVN_ID_MAP.get(src_cid)
                if target in {"traffic_cone", "barricade"}:
                    has_cone_or_barrier = True
                cid = CLASS_TO_ID[target] if target else None
                parsed_norm.append((cid, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))

            # Focus specifically on street construction frames with real cones or barriers!
            if not has_cone_or_barrier:
                continue

            stem_base = lbl_name.replace("/labels/", "/images/")[:-4]
            img_member = None
            for ext in (".jpg", ".jpeg", ".png"):
                if stem_base + ext in members:
                    img_member = members[stem_base + ext]
                    break
            if img_member is None:
                continue
            f_img = tf.extractfile(img_member)
            if f_img is None:
                continue
            img = decode_image_matching_dims(f_img.read())
            if img is None:
                continue
            h, w = img.shape[:2]
            pixel_boxes = [(cid, x1 * w, y1 * h, x2 * w, y2 * h) for cid, x1, y1, x2, y2 in parsed_norm]
            clean_id = Path(lbl_name).stem
            out_split = split_assigner(kept_frames, clean_id)
            make_prt = out_split != "ext_test" and (deterministic_hash_float(f"avn_prt:{clean_id}") < 0.65)
            wrote = write_sample(dataset_dir, img, pixel_boxes, out_split, f"EXT_AVN_{clean_id}", make_portrait=make_prt)
            if wrote > 0:
                counts[out_split] += wrote
                kept_frames += 1
    return counts


def harvest_avn_cones(dataset_dir: Path, work_dir: Path, max_train: int = 1900, max_val_total: int = 400) -> dict:
    cached = _read_done_marker(dataset_dir, "avn_cones")
    if cached:
        print(f"[SKIP] nuScenes/Argoverse2 Cones & Barriers already harvested: {cached}", flush=True)
        return cached

    print("\n=== [3/6] Harvesting nuScenes + Argoverse 2 Urban Cones & Barricades ===", flush=True)
    counts: Counter = Counter()
    val_tar = download_file(
        "https://huggingface.co/datasets/Aryan006/cone-distance-v1/resolve/main/shards/val_000.tar",
        work_dir / "avn_val_000.tar",
        timeout=300,
    )
    counts += _extract_avn_shard(
        val_tar,
        dataset_dir,
        split_assigner=lambda idx, _s: "ext_test" if idx < 250 else "val",
        max_keep=max_val_total,
    )
    val_tar.unlink(missing_ok=True)

    per_train_shard = max(1, (max_train + 1) // 2)
    for shard_name in ("train_000.tar", "train_001.tar"):
        tr_tar = download_file(
            f"https://huggingface.co/datasets/Aryan006/cone-distance-v1/resolve/main/shards/{shard_name}",
            work_dir / f"avn_{shard_name}",
            timeout=300,
        )
        counts += _extract_avn_shard(
            tr_tar,
            dataset_dir,
            split_assigner=lambda _idx, _s: "train",
            max_keep=per_train_shard,
        )
        tr_tar.unlink(missing_ok=True)

    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "avn_cones", stats)
    print(f"[DONE] nuScenes/Argoverse2 Cones & Barriers: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 4. TACO Street Litter & Garbage (`RandyHuynh5815/TACO-Waste-Recognition`)
# ---------------------------------------------------------------------------
def harvest_taco_trash(dataset_dir: Path, work_dir: Path, workers: int = 24) -> dict:
    cached = _read_done_marker(dataset_dir, "taco_trash")
    if cached:
        print(f"[SKIP] TACO Street Trash already harvested: {cached}", flush=True)
        return cached

    print("\n=== [4/6] Harvesting TACO Outdoor Street Litter & Garbage ===", flush=True)
    ann_path = download_file(
        "https://huggingface.co/datasets/RandyHuynh5815/TACO-Waste-Recognition/resolve/main/annotations.json",
        work_dir / "taco_annotations.json",
    )
    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    images = [img for img in payload.get("images", []) if int(img["id"]) in anns_by_img]
    images.sort(key=lambda info: deterministic_hash_float(f"taco:{info['file_name']}"))
    n_test = min(180, max(40, len(images) // 8))
    n_val = min(110, max(30, len(images) // 12))
    trash_cid = CLASS_TO_ID["trash"]

    def _fetch_taco(idx_info: tuple[int, dict]) -> tuple[str, int]:
        idx, info = idx_info
        split = "ext_test" if idx < n_test else ("val" if idx < n_test + n_val else "train")
        rel_file = info["file_name"]
        encoded_path = "/".join(urllib.parse.quote(part) for part in rel_file.split("/"))
        url = f"https://huggingface.co/datasets/RandyHuynh5815/TACO-Waste-Recognition/resolve/main/{encoded_path}"
        raw = fetch_bytes(url, timeout=25)
        if not raw:
            return split, 0
        img = decode_image_matching_dims(raw, info.get("width"), info.get("height"))
        if img is None:
            return split, 0
        h, w = img.shape[:2]
        frame_area = float(max(1, w * h))
        boxes: list[tuple[int | None, float, float, float, float]] = []
        for ann in anns_by_img[int(info["id"])]:
            bb = ann.get("bbox")
            if not bb or len(bb) != 4:
                continue
            x1, y1 = float(bb[0]), float(bb[1])
            bw, bh = float(bb[2]), float(bb[3])
            if bw <= 0 or bh <= 0:
                continue
            rel_area = (bw * bh) / frame_area
            # Keep visible litter/bags/cartons (>= 0.15% of frame) as `trash`; put microscopic cigarette specks in ignore/.
            if int(ann.get("iscrowd", 0)) == 1 or rel_area < 0.0015:
                boxes.append((None, x1, y1, x1 + bw, y1 + bh))
            else:
                boxes.append((trash_cid, x1, y1, x1 + bw, y1 + bh))
        clean_id = rel_file.replace("/", "_").rsplit(".", 1)[0]
        make_prt = split != "ext_test" and (deterministic_hash_float(f"taco_prt:{clean_id}") < 0.55)
        return split, write_sample(dataset_dir, img, boxes, split, f"EXT_TACO_{clean_id}", make_portrait=make_prt)

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_taco, enumerate(images)):
            counts[sp] += cnt
    ann_path.unlink(missing_ok=True)
    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "taco_trash", stats)
    print(f"[DONE] TACO Street Trash: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 5. Google Open Images V6/V7 Rare Sidewalk & Assistive Hazards (`EXT_OID_*`)
# ---------------------------------------------------------------------------
RARE_OID_FOCUS_CLASSES = set(OID_TRAIN_QUOTAS.keys())


def _stream_oid_csv_groups(
    csv_url: str,
    oid_s3_split: str,
    quotas: dict[str, int],
    quota_tracker: Counter,
    max_total_images: int,
) -> list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]]:
    """Stream an Open Images bbox CSV grouped by `ImageID` without writing 2.2 GB to disk."""

    selected: list[tuple[str, str, list[tuple[int | None, float, float, float, float]]]] = []
    req = urllib.request.Request(csv_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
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
            rows = list(group_iter)
            has_depiction_target = False
            wanted_classes: set[str] = set()
            norm_boxes: list[tuple[int | None, float, float, float, float]] = []

            for r in rows:
                mid = r[idx_mid]
                is_grp = idx_grp >= 0 and r[idx_grp] == "1"
                is_dep = idx_dep >= 0 and r[idx_dep] == "1"
                xmin, xmax = float(r[idx_xmin]), float(r[idx_xmax])
                ymin, ymax = float(r[idx_ymin]), float(r[idx_ymax])
                if xmax <= xmin or ymax <= ymin:
                    continue
                target = OID_MID_TO_CLASS.get(mid)
                if target is None:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_dep:
                    if target in RARE_OID_FOCUS_CLASSES:
                        has_depiction_target = True
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                if is_grp:
                    norm_boxes.append((None, xmin, ymin, xmax, ymax))
                    continue
                norm_boxes.append((CLASS_TO_ID[target], xmin, ymin, xmax, ymax))
                if target in quotas and quota_tracker[target] < quotas[target]:
                    wanted_classes.add(target)

            if has_depiction_target or not wanted_classes:
                continue

            selected.append((oid_s3_split, image_id, norm_boxes))
            for cls_name in wanted_classes:
                quota_tracker[cls_name] += 1

            if len(selected) >= max_total_images or all(quota_tracker[c] >= q for c, q in quotas.items()):
                break
    return selected


def harvest_open_images(dataset_dir: Path, workers: int = 32) -> dict:
    cached = _read_done_marker(dataset_dir, "open_images")
    if cached:
        print(f"[SKIP] Open Images V6/V7 already harvested: {cached}", flush=True)
        return cached

    print("\n=== [5/6] Harvesting Google Open Images V6/V7 Rare Sidewalk Hazards ===", flush=True)
    # 1) Validation CSV -> `ext_test` (strictly only the 5 rare classes in EXT_SCORED_BY_PREFIX["EXT_OID_"]) + `val`
    val_quotas = {k: max(2, min(80, max(1, v // 6))) for k, v in OID_TRAIN_QUOTAS.items()}
    val_tracker: Counter = Counter()
    val_items = _stream_oid_csv_groups(
        "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
        "validation",
        val_quotas,
        val_tracker,
        max_total_images=min(420, sum(val_quotas.values())),
    )

    # 2) Test CSV + Train CSV -> `train`
    train_tracker: Counter = Counter()
    train_items = _stream_oid_csv_groups(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        "test",
        OID_TRAIN_QUOTAS,
        train_tracker,
        max_total_images=1200,
    )
    if not all(train_tracker[c] >= q for c, q in OID_TRAIN_QUOTAS.items()):
        train_items.extend(
            _stream_oid_csv_groups(
                "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
                "train",
                OID_TRAIN_QUOTAS,
                train_tracker,
                max_total_images=2600 - len(train_items),
            )
        )
    print(f"Selected Open Images frames: val_pool={len(val_items)}, train_pool={len(train_items)} | quotas={dict(train_tracker)}", flush=True)

    ext_oid_scored_ids = {CLASS_TO_ID[c] for c in EXT_SCORED_BY_PREFIX["EXT_OID_"]}
    jobs: list[tuple[str, str, str, list[tuple[int | None, float, float, float, float]]]] = []
    ext_test_assigned = 0
    for s3_split, img_id, nboxes in val_items:
        has_rare_5 = any(cid in ext_oid_scored_ids for cid, *_ in nboxes if cid is not None)
        if has_rare_5 and ext_test_assigned < 180:
            jobs.append(("ext_test", s3_split, img_id, nboxes))
            ext_test_assigned += 1
        else:
            jobs.append(("val", s3_split, img_id, nboxes))
    for s3_split, img_id, nboxes in train_items:
        jobs.append(("train", s3_split, img_id, nboxes))

    def _fetch_oid(job: tuple[str, str, str, list]) -> tuple[str, int]:
        out_split, s3_split, img_id, nboxes = job
        url = f"https://open-images-dataset.s3.amazonaws.com/{s3_split}/{img_id}.jpg"
        raw = fetch_bytes(url, timeout=20)
        if not raw:
            return out_split, 0
        img = decode_image_matching_dims(raw)
        if img is None:
            return out_split, 0
        h, w = img.shape[:2]
        pboxes = [(cid, x1 * w, y1 * h, x2 * w, y2 * h) for cid, x1, y1, x2, y2 in nboxes]
        make_prt = out_split != "ext_test" and (deterministic_hash_float(f"oid_prt:{img_id}") < 0.50)
        return out_split, write_sample(dataset_dir, img, pboxes, out_split, f"EXT_OID_{img_id}", make_portrait=make_prt)

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_oid, jobs):
            counts[sp] += cnt
    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "open_images", stats)
    print(f"[DONE] Open Images V6/V7: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 6. MS COCO 2017 Positive Multi-Camera Rare/Furniture Hazards (`EXT_COCO_*`)
# ---------------------------------------------------------------------------
def _select_coco_positive_jobs(
    instances_json: Path,
    coco_http_split: str,
    quotas: dict[str, int],
    max_images: int,
) -> list[tuple[str, dict, list[tuple[int | None, float, float, float, float]]]]:
    payload = json.loads(instances_json.read_text(encoding="utf-8"))
    cat_id_to_target: dict[int, str | None] = {}
    for cat in payload.get("categories", []):
        cat_id_to_target[int(cat["id"])] = COCO_NAME_TO_CLASS.get(cat["name"].lower().strip())

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    images = [img for img in payload.get("images", []) if int(img["id"]) in anns_by_img]
    images.sort(key=lambda info: deterministic_hash_float(f"coco_pos:{coco_http_split}:{info['file_name']}"))

    tracker: Counter = Counter()
    selected = []
    for info in images:
        anns = anns_by_img[int(info["id"])]
        boxes: list[tuple[int | None, float, float, float, float]] = []
        wanted: set[str] = set()
        for ann in anns:
            bb = ann.get("bbox")
            if not bb or len(bb) != 4 or bb[2] <= 0 or bb[3] <= 0:
                continue
            x1, y1, bw, bh = (float(v) for v in bb)
            target = cat_id_to_target.get(int(ann["category_id"]))
            if target is None or int(ann.get("iscrowd", 0)) == 1:
                boxes.append((None, x1, y1, x1 + bw, y1 + bh))
            else:
                boxes.append((CLASS_TO_ID[target], x1, y1, x1 + bw, y1 + bh))
                if target in quotas and tracker[target] < quotas[target]:
                    wanted.add(target)
        if not wanted:
            continue
        selected.append((coco_http_split, info, boxes))
        for c in wanted:
            tracker[c] += 1
        if len(selected) >= max_images or all(tracker[c] >= q for c, q in quotas.items()):
            break
    return selected


def harvest_coco_positives(dataset_dir: Path, work_dir: Path, workers: int = 32) -> dict:
    cached = _read_done_marker(dataset_dir, "coco_pos")
    if cached:
        print(f"[SKIP] COCO 2017 Positives already harvested: {cached}", flush=True)
        return cached

    print("\n=== [6/6] Harvesting MS COCO 2017 Positive Multi-Camera Rare Hazards ===", flush=True)
    ann_zip = download_file(
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        work_dir / "annotations_trainval2017.zip",
        timeout=300,
    )
    ann_dir = work_dir / "annotations"
    if not (ann_dir / "instances_val2017.json").exists() or not (ann_dir / "instances_train2017.json").exists():
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", work_dir)
            zf.extract("annotations/instances_train2017.json", work_dir)

    val_quotas = {k: max(25, v // 7) for k, v in COCO_RARE_QUOTAS.items()}
    val_selected = _select_coco_positive_jobs(ann_dir / "instances_val2017.json", "val2017", val_quotas, max_images=340)
    train_selected = _select_coco_positive_jobs(ann_dir / "instances_train2017.json", "train2017", COCO_RARE_QUOTAS, max_images=2100)

    jobs: list[tuple[str, str, dict, list]] = []
    for idx, (http_split, info, boxes) in enumerate(val_selected):
        out_split = "ext_test" if idx < 200 else "val"
        jobs.append((out_split, http_split, info, boxes))
    for http_split, info, boxes in train_selected:
        jobs.append(("train", http_split, info, boxes))

    def _fetch_coco(job: tuple[str, str, dict, list]) -> tuple[str, int]:
        out_split, http_split, info, boxes = job
        fname = info["file_name"]
        url = f"http://images.cocodataset.org/{http_split}/{fname}"
        raw = fetch_bytes(url, timeout=20)
        if not raw:
            return out_split, 0
        img = decode_image_matching_dims(raw, info.get("width"), info.get("height"))
        if img is None:
            return out_split, 0
        stem_id = fname.rsplit(".", 1)[0]
        make_prt = out_split != "ext_test" and (deterministic_hash_float(f"coco_prt:{stem_id}") < 0.50)
        return out_split, write_sample(dataset_dir, img, boxes, out_split, f"EXT_COCO_{stem_id}", make_portrait=make_prt)

    counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, cnt in pool.map(_fetch_coco, jobs):
            counts[sp] += cnt
    stats = {k: int(counts[k]) for k in ("train", "val", "ext_test")}
    _write_done_marker(dataset_dir, "coco_pos", stats)
    print(f"[DONE] COCO 2017 Positives: {stats}", flush=True)
    return stats


def save_external_delta_tar(dataset_dir: Path, tar_path: Path) -> None:
    """Archive only `EXT_*` files (`train`, `val`, `ext_test`) into a reusable Drive delta `.tar`."""

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    partial = tar_path.with_name(tar_path.name + ".partial")
    added = 0
    with tarfile.open(partial, "w") as tf:
        for kind in ("images", "labels", "ignore"):
            for split in ("train", "val", "ext_test"):
                folder = dataset_dir / kind / split
                if not folder.exists():
                    continue
                for path in sorted(folder.glob("EXT_*")):
                    tf.add(path, arcname=f"{dataset_dir.name}/{kind}/{split}/{path.name}")
                    added += 1
        for marker in sorted(dataset_dir.glob(".ext_*_done.json")):
            tf.add(marker, arcname=f"{dataset_dir.name}/{marker.name}")
    partial.replace(tar_path)
    print(f"[CACHED] Saved {added} EXT_* files ({tar_path.stat().st_size / (1024**3):.2f} GiB) -> {tar_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harvest 6 external diverse object detection datasets.")
    parser.add_argument("--output", type=Path, default=Path("datasets/colab_finetune"), help="Target YOLO dataset root.")
    parser.add_argument("--work", type=Path, default=Path("/content/ext_harvest_work"), help="Temporary download scratch dir.")
    parser.add_argument("--cache-tar", type=Path, default=None, help="Optional Google Drive delta .tar cache path.")
    parser.add_argument("--workers", type=int, default=28, help="HTTP download threads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_split_dirs(args.output)

    if args.cache_tar and args.cache_tar.exists():
        existing_ext = list((args.output / "images" / "train").glob("EXT_*.jpg"))
        if not existing_ext:
            print(f"Restoring cached external delta tar {args.cache_tar} -> {args.output.parent} ...", flush=True)
            with tarfile.open(args.cache_tar, "r") as tf:
                tf.extractall(args.output.parent)
            print("Restored external multi-domain delta from cache!", flush=True)
            return

    args.work.mkdir(parents=True, exist_ok=True)
    summary = {
        "bdd100k": harvest_bdd100k(args.output, args.work, workers=args.workers),
        "exdark": harvest_exdark(args.output, args.work),
        "avn_cones": harvest_avn_cones(args.output, args.work),
        "taco_trash": harvest_taco_trash(args.output, args.work, workers=args.workers),
        "open_images": harvest_open_images(args.output, workers=args.workers),
        "coco_pos": harvest_coco_positives(args.output, args.work, workers=args.workers),
    }
    print("\n=== External Multi-Source Harvest Summary ===", flush=True)
    totals: Counter = Counter()
    for src, st in summary.items():
        print(f"  {src:<14}: {st}", flush=True)
        for k, v in st.items():
            totals[k] += v
    print(f"  {'TOTAL EXT':<14}: {dict(totals)}", flush=True)

    shutil.rmtree(args.work, ignore_errors=True)
    if args.cache_tar:
        save_external_delta_tar(args.output, args.cache_tar)


if __name__ == "__main__":
    main()
