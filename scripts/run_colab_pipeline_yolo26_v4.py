"""Turnkey Colab A100 Pipeline for YOLO26m v4 (34-Class Expansion: + `crosswalk`, `door`, `stairs`).

End-to-end execution stages on Colab A100 NVMe + Google Drive (`MyDrive/gilnun_sidewalk`):
1. Upgrades `ultralytics>=8.4.0,<9.0.0` and checks out latest `main` of `circle-commit/Gilnun`.
2. Restores all cached 31-class training & evaluation splits (`finetune_31c.tar`, `rare_delta`,
   `v3_delta`, `v4_ext_delta`, `v5_weak_delta`, `v6_night_indoor_delta`, and COCO pure negatives)
   onto fast local `/content` NVMe.
3. Harvests (or restores cached `finetune_34c_v7_nav_delta.tar`) the `EXT4_*` 34-class navigation delta
   (`EXT4_ROD_*` crosswalks & stairs, `EXT4_CDS_*` day/night/rain crosswalks, `EXT4_OID_*` doors & stairs)
   including the 5th held-out portrait benchmark `nav_test`.
4. Runs 31-class `yolo26m_31c_v3/weights/best.pt` teacher pseudo-labeling onto `EXT4_*` train/val frames
   so every new crosswalk/door/stairs frame also carries full 31-class sidewalk obstacle boxes.
5. **Stage A (~5 min on A100)** — Warm-starts a fast 34-class navigation specialist (`yolo26m_34c_nav_spec`,
   1 head-warmup + 3 full epochs on `EXT4_*` + 4,000 31c replay frames) and uses it at strict high
   confidence (`>= 0.62`) to back-fill unlabeled Korean crosswalks, storefront doors, and stairs across
   existing `Bbox_*` / `FP_*` / `EXT_*` train/val images while filtering unlabeled room doors out of
   empty `NEG_COCO_*` backgrounds.
6. **Stage B (Full 34-Class Fine-Tuning)** — Prefix-preserving warm-start from `yolo26m_31c_v3/weights/best.pt`
   (`31 -> 34` classes, preserving 100% of learned weights & biases for classes `0..30`):
   - Phase 1: 2 epochs backbone-frozen head warmup (`freeze=10`, `lr0=0.003`)
   - Phase 2: 10 epochs full-network `MuSGD` cosine fine-tuning (`imgsz=960`, `lr0=0.00085`, `close_mosaic=3`),
     saving checkpoints to Google Drive every epoch (`yolo26m_34c_v4`).
7. **Stage C (Leak-Free 34-Class Threshold Calibration & 5-Suite Evaluation)** — Calibrates all 34 per-class
   thresholds on a 50/50 contiguous-block split (enforcing `OUTDOOR_ONLY_INDOOR_GUARD` on `crosswalk`),
   compares `YOLO26m_v3 (31c)` vs `YOLO26m_v4 (34c)` across `sidewalk28`, `fp31`, `indoor`, `ext`, and `nav34`,
   and exports `sidewalk_detector.onnx` (`960x544`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import yaml


EXCLUDED_COCO_CATEGORY_IDS = {
    1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 18, 27, 31, 33, 62, 63, 64, 67,
}


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ensure_dependencies() -> None:
    run([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "ultralytics>=8.4.0,<9.0.0", "onnx", "onnxslim", "pyyaml", "opencv-python-headless",
    ])
    ver = subprocess.check_output(
        [sys.executable, "-c", "import ultralytics; print(ultralytics.__version__)"],
        text=True,
    ).strip()
    print(f"Verified ultralytics version: {ver}", flush=True)


def path_stem(filename: str) -> str:
    return filename.rsplit(".", 1)[0]


def harvest_coco_hard_negatives(dataset_dir: pathlib.Path) -> None:
    import cv2
    import numpy as np

    marker = dataset_dir / ".coco_negatives_done"
    if marker.exists():
        print("COCO pure hard negatives already present.", flush=True)
        return

    work = pathlib.Path("/content/coco_neg_work")
    work.mkdir(parents=True, exist_ok=True)
    ann_zip = work / "annotations_trainval2017.zip"
    val_zip = work / "val2017.zip"

    if not ann_zip.exists():
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            ann_zip,
        )
    if not val_zip.exists():
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/zips/val2017.zip",
            val_zip,
        )

    ann_dir = work / "annotations"
    if not (ann_dir / "instances_val2017.json").exists():
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", work)
            zf.extract("annotations/instances_train2017.json", work)
    val_img_dir = work / "val2017"
    if not val_img_dir.exists():
        with zipfile.ZipFile(val_zip, "r") as zf:
            zf.extractall(work)

    def pure_negative_images(instances_json: pathlib.Path) -> list[dict]:
        payload = json.loads(instances_json.read_text(encoding="utf-8"))
        bad_img_ids: set[int] = set()
        has_any_ann: set[int] = set()
        for ann in payload["annotations"]:
            iid = int(ann["image_id"])
            has_any_ann.add(iid)
            if int(ann["category_id"]) in EXCLUDED_COCO_CATEGORY_IDS:
                bad_img_ids.add(iid)
        return [
            img for img in payload["images"]
            if int(img["id"]) in has_any_ann and int(img["id"]) not in bad_img_ids
        ]

    for split in ("train", "val", "indoor_test"):
        for kind in ("images", "labels", "ignore"):
            (dataset_dir / kind / split).mkdir(parents=True, exist_ok=True)

    def save_neg_frame(img_bgr, split: str, stem: str, make_portrait: bool) -> int:
        if img_bgr is None:
            return 0
        h, w = img_bgr.shape[:2]
        long_side = 1280 if split == "indoor_test" else 960
        scale = long_side / max(w, h)
        resized = (
            cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else img_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return 0
        (dataset_dir / "images" / split / f"{stem}.jpg").write_bytes(buf.tobytes())
        (dataset_dir / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
        (dataset_dir / "ignore" / split / f"{stem}.txt").write_text("", encoding="utf-8")
        count = 1
        if make_portrait and w > h:
            crop_w = max(32, min(w, round(h * 9 / 16)))
            left = (w - crop_w) // 2
            prt = img_bgr[:, left : left + crop_w]
            ok2, buf2 = cv2.imencode(".jpg", prt, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok2:
                p_stem = f"{stem}_PRT"
                (dataset_dir / "images" / split / f"{p_stem}.jpg").write_bytes(buf2.tobytes())
                (dataset_dir / "labels" / split / f"{p_stem}.txt").write_text("", encoding="utf-8")
                (dataset_dir / "ignore" / split / f"{p_stem}.txt").write_text("", encoding="utf-8")
                count += 1
        return count

    val_negs = pure_negative_images(ann_dir / "instances_val2017.json")
    rng = random.Random(42)
    rng.shuffle(val_negs)
    for idx, info in enumerate(val_negs):
        img = cv2.imread(str(val_img_dir / info["file_name"]), cv2.IMREAD_COLOR)
        stem = f"NEG_COCO_V_{path_stem(info['file_name'])}"
        if idx < 250:
            save_neg_frame(img, "indoor_test", stem, make_portrait=False)
        elif idx < 400:
            save_neg_frame(img, "val", stem, make_portrait=True)
        else:
            save_neg_frame(img, "train", stem, make_portrait=True)

    train_negs = pure_negative_images(ann_dir / "instances_train2017.json")
    rng.shuffle(train_negs)
    chosen_train = train_negs[:1600]

    def fetch_train_neg(info: dict) -> int:
        fname = info["file_name"]
        try:
            with urllib.request.urlopen(f"http://images.cocodataset.org/train2017/{fname}", timeout=15) as resp:
                raw = resp.read()
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            return save_neg_frame(img, "train", f"NEG_COCO_T_{path_stem(fname)}", make_portrait=(int(info["id"]) % 2 == 0))
        except Exception:
            return 0

    with ThreadPoolExecutor(max_workers=32) as pool:
        sum(pool.map(fetch_train_neg, chosen_train))

    shutil.rmtree(work, ignore_errors=True)
    marker.touch()


def unpack_tar_via_nvme(drive_tar: pathlib.Path, extract_parent: pathlib.Path) -> None:
    assert drive_tar.exists(), f"Missing cached tar on Drive: {drive_tar}"
    local_tar = pathlib.Path("/content") / drive_tar.name
    expected = drive_tar.stat().st_size
    if not local_tar.exists() or local_tar.stat().st_size != expected:
        print(f"Copying {drive_tar.name} ({expected / 1e9:.2f} GB) to local NVMe...", flush=True)
        shutil.copy2(drive_tar, local_tar)
    print(f"Unpacking {local_tar.name} onto local NVMe...", flush=True)
    extract_parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local_tar, "r") as tar:
        tar.extractall(extract_parent)
    local_tar.unlink(missing_ok=True)


def build_specialist_yaml(dataset_dir: pathlib.Path, active_34_names: list[str]) -> pathlib.Path:
    """Create a compact specialist training config (`EXT4_*` + 4,000 31c replay images) for fast back-fill."""

    train_dir = dataset_dir / "images" / "train"
    val_dir = dataset_dir / "images" / "val"
    ext4_train = sorted(p.name for p in train_dir.glob("EXT4_*.jpg"))
    base_train = sorted(
        p.name for p in train_dir.glob("*.jpg")
        if not p.name.startswith(("EXT4_", "NEG_"))
    )
    rng = random.Random(42)
    replay = rng.sample(base_train, min(4000, len(base_train)))
    spec_train_lines = [f"./images/train/{n}" for n in ext4_train] * 2 + [f"./images/train/{n}" for n in replay]
    rng.shuffle(spec_train_lines)
    (dataset_dir / "train_nav_specialist.txt").write_text("\n".join(spec_train_lines) + "\n", encoding="utf-8")

    ext4_val = sorted(p.name for p in val_dir.glob("EXT4_*.jpg"))
    base_val = sorted(p.name for p in val_dir.glob("*.jpg") if not p.name.startswith("EXT4_"))
    val_replay = rng.sample(base_val, min(800, len(base_val)))
    spec_val_lines = [f"./images/val/{n}" for n in sorted(ext4_val + val_replay)]
    (dataset_dir / "val_nav_specialist.txt").write_text("\n".join(spec_val_lines) + "\n", encoding="utf-8")

    spec_yaml = dataset_dir / "data_nav_specialist.yaml"
    spec_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "train_nav_specialist.txt",
                "val": "val_nav_specialist.txt",
                "names": dict(enumerate(active_34_names)),
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(
        f"Prepared nav specialist split: ext4_train={len(ext4_train)} (x2) + replay={len(replay)} "
        f"-> {len(spec_train_lines)} entries",
        flush=True,
    )
    return spec_yaml


def main() -> None:
    ensure_dependencies()

    repo = pathlib.Path("/content/Gilnun")
    if not repo.exists():
        run(["git", "clone", "https://github.com/circle-commit/Gilnun.git", str(repo)])
    os.chdir(repo)
    run(["git", "fetch", "origin", "main"])
    run(["git", "checkout", "-B", "main", "origin/main"])

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    import prepare_colab_finetune as pcf  # noqa: E402

    drive_dir = pathlib.Path("/content/drive/MyDrive/gilnun_sidewalk")
    dataset_dir = repo / "datasets" / "colab_finetune"

    # 1. Restore base 31-class multi-domain corpus onto `/content` NVMe
    if not (dataset_dir / "images" / "train").exists() or not any((dataset_dir / "images" / "train").glob("Bbox_*.jpg")):
        for tar_name in (
            "finetune_31c.tar",
            "finetune_31c_rare_delta.tar",
            "finetune_31c_v3_delta.tar",
        ):
            unpack_tar_via_nvme(drive_dir / tar_name, dataset_dir.parent)
    else:
        print("Existing AI Hub + v3 base dataset found on local NVMe — reusing!", flush=True)

    harvest_coco_hard_negatives(dataset_dir)

    for delta_prefix, tar_name in (
        ("EXT_*", "finetune_31c_v4_ext_delta.tar"),
        ("EXTW_*", "finetune_31c_v5_weak_delta.tar"),
        ("EXT3_*", "finetune_31c_v6_night_indoor_delta.tar"),
    ):
        if not any((dataset_dir / "images" / "train").glob(f"{delta_prefix}.jpg")):
            if (drive_dir / tar_name).exists():
                unpack_tar_via_nvme(drive_dir / tar_name, dataset_dir.parent)

    v3_best = drive_dir / "yolo26m_31c_v3" / "weights" / "best.pt"
    if not v3_best.exists():
        v3_best = repo / "runs" / "sidewalk" / "yolo26m_31c" / "weights" / "best.pt"
    assert v3_best.exists(), f"Missing YOLO26m v3 base checkpoint at {v3_best}"

    # 2. Harvest (or restore cached) v4 Navigation Delta (`EXT4_ROD_*`, `EXT4_CDS_*`, `EXT4_OID_*`)
    v4_nav_tar = drive_dir / "finetune_34c_v7_nav_delta.tar"
    if any((dataset_dir / "images" / "train").glob("EXT4_*.jpg")):
        print("EXT4 navigation delta already unpacked on local NVMe — reusing!", flush=True)
    elif v4_nav_tar.exists():
        unpack_tar_via_nvme(v4_nav_tar, dataset_dir.parent)
    else:
        run([
            "python3", "-u", "scripts/harvest_v4_navigation_delta.py",
            "--output", str(dataset_dir),
            "--work", "/content/ext4_harvest_work",
            "--cache-tar", str(v4_nav_tar),
            "--workers", "28",
        ])

    v4_labels_cache_tar = drive_dir / "finetune_34c_v7_final_labels.tar"
    v4_data_marker = dataset_dir / ".yolo26_v4_full34_dataset_ready"
    ext4_pseudo_marker = dataset_dir / ".yolo26_v4_base31_pseudo_done"
    if not v4_data_marker.exists() and v4_labels_cache_tar.exists():
        print(f"Restoring finalized 34-class labels & split lists from {v4_labels_cache_tar.name}...", flush=True)
        unpack_tar_via_nvme(v4_labels_cache_tar, dataset_dir)
        ext4_pseudo_marker.touch()
        v4_data_marker.touch()

    # 3. Fill 31-class sidewalk obstacle labels onto `EXT4_*` train/val frames using `v3_best`
    if not ext4_pseudo_marker.exists():
        run([
            "python3", "-u", "scripts/prepare_colab_finetune.py",
            "--finalize-only",
            "--include-nav-v4",
            "--teacher", str(v3_best),
            "--pseudo-imgsz", "960",
            "--pseudo-batch", "48",
            "--repeat-threshold", "0.10",
            "--max-repeat", "10.0",
        ])
        ext4_pseudo_marker.touch()

    # 4. Stage A: Train fast 34-class Nav Specialist (~5 min on A100) to back-fill Korean crosswalks/doors/stairs
    spec_name = "yolo26m_34c_nav_spec"
    spec_best = drive_dir / spec_name / "weights" / "best.pt"
    if not spec_best.exists():
        spec_yaml = build_specialist_yaml(dataset_dir, list(pcf.ALL_34_CLASSES))
        run([
            "python3", "-u", "-m", "vision.finetune",
            "--weights", str(v3_best),
            "--data", str(spec_yaml),
            "--project", str(drive_dir),
            "--name", spec_name,
            "--imgsz", "960",
            "--head-warmup-epochs", "1",
            "--epochs", "3",
            "--warmup-epochs", "0.5",
            "--optimizer", "MuSGD",
            "--lr0", "0.0012",
            "--lrf", "0.10",
            "--close-mosaic", "1",
            "--patience", "4",
        ])
    assert spec_best.exists(), f"Missing nav specialist checkpoint at {spec_best}"

    # 5. Back-fill Korean crosswalks/doors/stairs & clean unlabeled room doors from NEG_COCO_*, plus hard mining
    if not v4_data_marker.exists():
        run([
            "python3", "-u", "scripts/prepare_colab_finetune.py",
            "--finalize-only",
            "--include-nav-v4",
            "--skip-pseudo",
            "--nav-specialist-teacher", str(spec_best),
            "--hard-mine-weights", str(v3_best),
            "--pseudo-imgsz", "960",
            "--pseudo-batch", "48",
            "--repeat-threshold", "0.10",
            "--max-repeat", "10.0",
            "--neg-repeat", "1.8",
            "--indoor-pos-repeat", "1.8",
            "--boost-class", "crosswalk=2.6",
            "--boost-class", "door=3.0",
            "--boost-class", "stairs=2.8",
            "--boost-class", "trash_bin=3.0",
            "--boost-class", "traffic_cone=2.6",
            "--boost-class", "truck=2.2",
            "--boost-class", "traffic_light=2.2",
            "--boost-class", "table=2.4",
            "--boost-class", "chair=2.2",
            "--boost-class", "bench=2.2",
            "--boost-class", "carrier=2.4",
            "--boost-class", "barricade=2.2",
            "--boost-class", "scooter=3.8",
            "--boost-class", "wheelchair=2.6",
            "--boost-class", "stroller=3.4",
        ])
        v4_data_marker.touch()
        if not v4_labels_cache_tar.exists():
            tmp_tar = pathlib.Path("/content") / v4_labels_cache_tar.name
            with tarfile.open(tmp_tar, "w") as tar:
                for rel in ("labels", "ignore"):
                    if (dataset_dir / rel).exists():
                        tar.add(dataset_dir / rel, arcname=rel)
                for pat in ("*.txt", "*.yaml", ".hard_mined_*.json"):
                    for fpath in dataset_dir.glob(pat):
                        tar.add(fpath, arcname=fpath.name)
            shutil.copy2(tmp_tar, v4_labels_cache_tar)
            tmp_tar.unlink(missing_ok=True)
            print(f"Cached finalized 34-class labels & split lists -> {v4_labels_cache_tar}", flush=True)

    # 6. Stage B: Full 34-class warm-start training from `yolo26m_31c_v3` (2 head-warmup + 10 full MuSGD epochs)
    out_project = str(drive_dir)
    run_name = "yolo26m_34c_v4"
    best_v4 = pathlib.Path(out_project) / run_name / "weights" / "best.pt"
    results_csv = pathlib.Path(out_project) / run_name / "results.csv"
    completed_epochs = (
        max(0, len([ln for ln in results_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]) - 1)
        if results_csv.exists()
        else 0
    )
    if best_v4.exists() and completed_epochs >= 6 and os.environ.get("GILNUN_FORCE_FULL_EPOCHS") != "1":
        print(
            f"\nFound converged YOLO26m v4 checkpoint at {best_v4} ({completed_epochs} full epochs completed); "
            "proceeding directly to Stage C threshold calibration & 5-suite evaluation!",
            flush=True,
        )
    else:
        run([
            "python3", "-u", "-m", "vision.finetune",
            "--weights", str(v3_best),
            "--data", "datasets/colab_finetune/data_finetune.yaml",
            "--project", out_project,
            "--name", run_name,
            "--imgsz", "960",
            "--head-warmup-epochs", "2",
            "--epochs", "10",
            "--warmup-epochs", "0.8",
            "--optimizer", "MuSGD",
            "--lr0", "0.00085",
            "--lrf", "0.05",
            "--weight-decay", "0.0007",
            "--hsv-v", "0.50",
            "--close-mosaic", "3",
            "--patience", "5",
        ])

    assert best_v4.exists(), f"Missing trained YOLO26m v4 checkpoint at {best_v4}"

    # 7. Stage C: Leak-free 50/50 threshold calibration across all 5 suites (`sidewalk28`, `fp31`, `indoor`, `ext`, `nav34`)
    eval_dir = pathlib.Path(out_project) / run_name / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    calib_thresh_json = eval_dir / "calibrated_thresholds.json"
    calib_report_json = eval_dir / "calibration_report.json"

    run([
        "python3", "-u", "scripts/calibrate_yolo26_thresholds.py",
        "--weights", str(best_v4),
        "--dataset-dir", str(dataset_dir),
        "--imgsz", "960",
        "--out-thresholds", str(calib_thresh_json),
        "--out-report", str(calib_report_json),
    ])

    suites = [
        ("sidewalk28", "datasets/colab_finetune/data_sidewalk_test.yaml", "test"),
        ("fp31",       "datasets/colab_finetune/data_fp_test.yaml",       "fp_test"),
        ("indoor",     "datasets/colab_finetune/data_indoor_test.yaml",   "indoor_test"),
        ("ext",        "datasets/colab_finetune/data_ext_test.yaml",      "ext_test"),
        ("nav34",      "datasets/colab_finetune/data_nav_test.yaml",      "nav_test"),
    ]

    summary: dict[str, dict] = {}
    for tag, d_yaml, split_name in suites:
        if not pathlib.Path(d_yaml).exists():
            continue

        v3_out = eval_dir / f"v3_{tag}_960.json"
        if not v3_out.exists():
            run([
                "python3", "-u", "-m", "vision.evaluate_app",
                "--weights", str(v3_best),
                "--data", d_yaml,
                "--split", split_name,
                "--imgsz", "960",
                "--out", str(v3_out),
            ])

        v4_cal_out = eval_dir / f"v4_{tag}_960_cal_thresh.json"
        run([
            "python3", "-u", "-m", "vision.evaluate_app",
            "--weights", str(best_v4),
            "--data", d_yaml,
            "--split", split_name,
            "--imgsz", "960",
            "--thresholds-json", str(calib_thresh_json),
            "--out", str(v4_cal_out),
        ])

        d3 = json.loads(v3_out.read_text(encoding="utf-8"))
        d4 = json.loads(v4_cal_out.read_text(encoding="utf-8"))
        summary[tag] = {
            "yolo26m_v3_31c": d3["overall"],
            "yolo26m_v4_34c_calibrated": d4["overall"],
            "new_nav_classes": {
                k: d4["classes"][k]
                for k in ("crosswalk", "door", "stairs")
                if k in d4.get("classes", {})
            },
        }

    print("\n================ YOLO26m v3 (31c) -> v4 (34c) 5-SUITE EVALUATION (960x544) ================", flush=True)
    for tag, entry in summary.items():
        o3 = entry["yolo26m_v3_31c"]
        o4 = entry["yolo26m_v4_34c_calibrated"]
        print(
            f"\n[{tag}]\n"
            f"  YOLO26m_v3 (31c) | Recall={o3['recall']*100:6.2f}% | Precision={o3['precision']*100:6.2f}% | TP={o3['tp']:5d} | FP={o3['fp']:5d}\n"
            f"  YOLO26m_v4 (34c) | Recall={o4['recall']*100:6.2f}% | Precision={o4['precision']*100:6.2f}% | TP={o4['tp']:5d} | FP={o4['fp']:5d}",
            flush=True,
        )
        for nav_cls, c_stats in entry["new_nav_classes"].items():
            if c_stats.get("labels", 0) > 0:
                print(
                    f"    + {nav_cls:<12} | Recall={c_stats['recall']*100:6.2f}% | "
                    f"Precision={c_stats['precision']*100:6.2f}% | labels={c_stats['labels']}",
                    flush=True,
                )

    (eval_dir / "v4_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    run([
        "python3", "-u", "frontend/Android/tools/export_onnx.py",
        "--weights", str(best_v4),
        "--imgsz", "960", "544",
        "--output", str(pathlib.Path(out_project) / run_name / "weights" / "sidewalk_detector.onnx"),
    ])
    print("\n=== ALL COLAB YOLO26M V4 (34-CLASS NAVIGATION EXPANSION) STEPS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
