"""Leak-free multi-domain per-class confidence threshold calibrator for YOLO26m.

Splits each of the 4 evaluation suites (`sidewalk_test`, `fp_test`, `indoor_test`, `ext_test`)
into contiguous 25-frame blocks:
- 50% Calibration Split (`(block_idx % 2) == 0`): used ONLY to fit per-class thresholds.
- 50% Untouched Verification Split (`(block_idx % 2) == 1`): never seen during fitting; used
  to verify out-of-sample generalization without leakage.

Enforces an indoor anti-hallucination guard on `indoor_test` calibration blocks so lowering
a threshold on outdoor hazards (`traffic_cone`, `scooter`, `barricade`, `car`, `pole`, etc.)
can never introduce indoor false-positive hallucinations.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
from ultralytics import YOLO
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision import evaluate_app as ea  # noqa: E402
from vision.device import default_device  # noqa: E402
from vision.thresholds import CLASS_CONFIDENCE_THRESHOLDS, DEFAULT_CONFIDENCE_THRESHOLD  # noqa: E402


SWEEP_THRESHOLDS: list[float] = [
    0.18, 0.20, 0.22, 0.24, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55
]

TIER_A = {
    "car", "truck", "bus", "motorcycle", "scooter", "bicycle",
    "wheelchair", "stroller", "dog", "traffic_cone", "bollard",
    "barricade", "fire_hydrant", "stairs",
}
TIER_B = {
    "person", "trash_bin", "stop", "bench", "potted_plant",
    "kiosk", "parking_meter", "traffic_light_controller", "power_controller",
    "crosswalk", "door",
}

OUTDOOR_ONLY_INDOOR_GUARD = {
    "car", "truck", "bus", "bicycle", "motorcycle", "scooter",
    "pole", "bollard", "barricade", "traffic_cone", "movable_signage", "stop",
    "crosswalk",
}


def tier_params(cname: str) -> tuple[float, float, float, float]:
    """Return `(f_beta, min_t, max_t, max_recall_drop_vs_old)` for `cname`."""

    if cname in TIER_A:
        return (1.75, 0.18, 0.38, 0.015)
    if cname in TIER_B:
        return (1.35, 0.18, 0.44, 0.025)
    return (1.00, 0.22, 0.55, 0.040)


def f_beta(tp: int, fp: int, labels: int, beta: float) -> float:
    if tp <= 0 or labels <= 0:
        return 0.0
    p = tp / float(tp + fp)
    r = tp / float(labels)
    b2 = beta * beta
    denom = b2 * p + r
    return (1.0 + b2) * p * r / denom if denom > 0 else 0.0


def split_blocks_50_50(records: list[dict], block_size: int = 25) -> tuple[list[dict], list[dict]]:
    """Split ordered frame records into 50% calibration and 50% untouched verification blocks."""

    calib = [rec for idx, rec in enumerate(records) if (idx // block_size) % 2 == 0]
    verify = [rec for idx, rec in enumerate(records) if (idx // block_size) % 2 == 1]
    return calib, verify


def collect_suite_records(
    model: YOLO,
    device: str,
    yaml_path: Path,
    split_name: str,
    suite_tag: str,
    imgsz: int = 960,
    min_conf: float = 0.16,
    batch_size: int = 32,
) -> list[dict]:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if split_name not in config:
        return []
    names = config["names"]
    root = Path(config["path"]) if config.get("path") else yaml_path.parent
    images, val_dir = ea.resolve_split(root, config[split_name])
    if not images:
        return []

    data_id = {name: cid for cid, name in names.items()}
    model_to_data = {mid: data_id[name] for mid, name in model.names.items() if name in data_id}
    default_scored, prefix_scored, unify = ea.scoring_rules(config, set(model_to_data.values()))
    id_to_name = {cid: name for cid, name in names.items()}

    records: list[dict] = []
    batch_views = []
    batch_meta = []

    def flush() -> None:
        if not batch_views:
            return
        results = model.predict(
            batch_views,
            imgsz=imgsz,
            conf=min_conf,
            iou=ea.APP_NMS_IOU,
            max_det=100,
            device=device,
            verbose=False,
        )
        for res, meta in zip(results, batch_meta):
            view_area = meta["view_area"]
            img_scored = meta["img_scored"]
            preds = []
            for cls_t, score_t, xyxy in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy.tolist()):
                raw_name = model.names[int(cls_t)]
                mapped = model_to_data.get(int(cls_t))
                if mapped in img_scored and ea.area(tuple(xyxy)) / view_area >= ea.APP_MIN_AREA:
                    # Keep both `raw_name` (used by ObjectDetector's threshold lookup!) and unified `eval_name`.
                    preds.append((
                        raw_name,
                        id_to_name[unify(mapped)],
                        round(float(score_t), 5),
                        [round(float(v), 2) for v in xyxy],
                    ))
            records.append({
                "stem": meta["stem"],
                "suite": suite_tag,
                "labels": meta["labels"],
                "cut_off": meta["cut_off"],
                "ignored": meta["ignored"],
                "preds": preds,
            })
        batch_views.clear()
        batch_meta.clear()

    print(f"Collecting raw predictions (conf={min_conf}) on {suite_tag} ({len(images)} images)...", flush=True)
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        rect = ea.view_rect(w, h, full_frame=False)
        left, top, vw, vh = rect
        view = image[top : top + vh, left : left + vw]
        view_area = vw * vh
        img_scored = ea.active_scored_for_stem(image_path.stem, default_scored, prefix_scored)

        lbl_path = val_dir.parent.parent / "labels" / val_dir.name / f"{image_path.stem}.txt"
        in_view, cut_off = ea.labels_in_view(lbl_path, w, h, rect)
        labels = [
            (id_to_name[unify(cls)], list(box))
            for cls, box in in_view
            if cls in img_scored and ea.area(box) / view_area >= ea.APP_MIN_AREA
        ]
        cut_boxes = [(id_to_name[unify(cls)], list(box)) for cls, box in cut_off if unify(cls) in id_to_name]
        ignored = [list(box) for box in ea.ignored_in_view(val_dir, image_path.stem, w, h, rect)]

        batch_views.append(view)
        batch_meta.append({
            "stem": image_path.stem,
            "view_area": view_area,
            "img_scored": img_scored,
            "labels": labels,
            "cut_off": cut_boxes,
            "ignored": ignored,
        })
        if len(batch_views) >= batch_size:
            flush()
    flush()
    return records


def score_records(
    records: list[dict],
    thresholds: dict[str, float],
    default_t: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"labels": 0, "tp": 0, "fp": 0})
    for rec in records:
        labels = rec["labels"]
        cut_off = rec["cut_off"]
        ignored = [tuple(b) for b in rec["ignored"]]

        filtered = [
            (eval_name, score, tuple(box))
            for raw_name, eval_name, score, box in rec["preds"]
            if score >= thresholds.get(raw_name, default_t)
        ]
        filtered.sort(key=lambda item: -item[1])
        filtered = filtered[: ea.APP_MAX_DETECTIONS]

        for cname in {c for c, _ in labels} | {c for c, _, _ in filtered}:
            remaining = [tuple(box) for c, box in labels if c == cname]
            counts[cname]["labels"] += len(remaining)
            for _, _, box in (d for d in filtered if d[0] == cname):
                best = max(remaining, key=lambda lbl: ea.iou(box, lbl), default=None)
                if best is not None and ea.iou(box, best) >= 0.5:
                    remaining.remove(best)
                    counts[cname]["tp"] += 1
                elif not any(c == cname and ea.iou(box, tuple(cut)) >= 0.5 for c, cut in cut_off) and not any(
                    ea.iou(box, ign) >= 0.5 for ign in ignored
                ):
                    counts[cname]["fp"] += 1
    return counts


def fit_calibrated_thresholds(
    calib_records: list[dict],
    class_names: list[str],
    base_thresholds: dict[str, float],
) -> dict[str, float]:
    """Fit per-class thresholds strictly on `calib_records` with indoor anti-hallucination guard."""

    indoor_calib = [r for r in calib_records if r["suite"] == "indoor"]
    calib_by_t = {t: score_records(calib_records, {}, default_t=t) for t in SWEEP_THRESHOLDS}
    indoor_by_t = {t: score_records(indoor_calib, {}, default_t=t) for t in SWEEP_THRESHOLDS} if indoor_calib else {}
    base_scored = score_records(calib_records, base_thresholds, default_t=DEFAULT_CONFIDENCE_THRESHOLD)
    base_indoor = score_records(indoor_calib, base_thresholds, default_t=DEFAULT_CONFIDENCE_THRESHOLD) if indoor_calib else {}

    learned: dict[str, float] = {}
    for cname in class_names:
        old_t = float(base_thresholds.get(cname, DEFAULT_CONFIDENCE_THRESHOLD))
        beta, min_t, max_t, max_r_drop = tier_params(cname)
        b_cnt = base_scored.get(cname, {"labels": 0, "tp": 0, "fp": 0})
        n_lbl = b_cnt["labels"]

        # Note: `fp_test` merges `truck` and `bus` into `car` during `fp_test` scoring, while `ext_test` and
        # `sidewalk_test` score `truck` and `bus` under their own names (`n_lbl >= 15`).
        if n_lbl < 6:
            learned[cname] = old_t
            continue

        old_r = b_cnt["tp"] / float(n_lbl)
        old_in_fp = base_indoor.get(cname, {"fp": 0})["fp"]

        best_t = old_t
        best_obj = f_beta(b_cnt["tp"], b_cnt["fp"], n_lbl, beta)

        for t in SWEEP_THRESHOLDS:
            if not (min_t <= t <= max_t):
                continue
            cand = calib_by_t[t].get(cname, {"labels": 0, "tp": 0, "fp": 0})
            r = cand["tp"] / float(n_lbl)
            p = cand["tp"] / float(cand["tp"] + cand["fp"]) if (cand["tp"] + cand["fp"]) > 0 else 0.0
            if old_r - r > max_r_drop:
                continue
            if t < 0.24 and p < 0.55:
                continue

            # Indoor anti-hallucination guard: never allow outdoor-only hazards to introduce indoor FPs.
            if indoor_by_t and cname in OUTDOOR_ONLY_INDOOR_GUARD:
                in_fp = indoor_by_t[t].get(cname, {"fp": 0})["fp"]
                if in_fp > old_in_fp:
                    continue

            obj = f_beta(cand["tp"], cand["fp"], n_lbl, beta)
            if obj > best_obj + 1e-4:
                best_obj = obj
                best_t = t

        learned[cname] = round(float(best_t), 2)
    return learned


def summarize_overall(counts: dict[str, dict[str, int]]) -> dict[str, float | int]:
    tp = sum(v["tp"] for v in counts.values())
    fp = sum(v["fp"] for v in counts.values())
    lbl = sum(v["labels"] for v in counts.values())
    return {
        "labels": lbl,
        "tp": tp,
        "fp": fp,
        "recall": tp / float(lbl) if lbl > 0 else 0.0,
        "precision": tp / float(tp + fp) if (tp + fp) > 0 else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate per-class confidence thresholds for YOLO26m.")
    parser.add_argument("--weights", type=Path, required=True, help="Trained YOLO26m best.pt.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/colab_finetune"), help="Dataset root.")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size.")
    parser.add_argument("--out-thresholds", type=Path, required=True, help="Output calibrated_thresholds.json path.")
    parser.add_argument("--out-report", type=Path, required=True, help="Output calibration_report.json path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    device = default_device()
    class_names = [model.names[i] for i in range(len(model.names))]

    suites = [
        ("sidewalk28", args.dataset_dir / "data_sidewalk_test.yaml", "test"),
        ("fp31",       args.dataset_dir / "data_fp_test.yaml",       "fp_test"),
        ("indoor",     args.dataset_dir / "data_indoor_test.yaml",   "indoor_test"),
        ("ext",        args.dataset_dir / "data_ext_test.yaml",      "ext_test"),
        ("nav34",      args.dataset_dir / "data_nav_test.yaml",      "nav_test"),
    ]

    calib_all: list[dict] = []
    verify_by_suite: dict[str, list[dict]] = {}
    full_by_suite: dict[str, list[dict]] = {}

    for tag, y_path, sp_name in suites:
        if not y_path.exists():
            continue
        recs = collect_suite_records(model, device, y_path, sp_name, tag, imgsz=args.imgsz)
        c_recs, v_recs = split_blocks_50_50(recs, block_size=25)
        calib_all.extend(c_recs)
        verify_by_suite[tag] = v_recs
        full_by_suite[tag] = recs

    learned = fit_calibrated_thresholds(calib_all, class_names, CLASS_CONFIDENCE_THRESHOLDS)

    changed = {
        k: {"old": CLASS_CONFIDENCE_THRESHOLDS.get(k, DEFAULT_CONFIDENCE_THRESHOLD), "new": v}
        for k, v in learned.items()
        if abs(v - CLASS_CONFIDENCE_THRESHOLDS.get(k, DEFAULT_CONFIDENCE_THRESHOLD)) >= 0.005
    }
    print(f"\n=== Calibrated Threshold Adjustments ({len(changed)}/{len(class_names)} classes updated) ===", flush=True)
    for k, diff in changed.items():
        print(f"  {k:<26}: {diff['old']:.2f} -> {diff['new']:.2f}", flush=True)

    verify_all = [r for recs in verify_by_suite.values() for r in recs]
    report = {
        "weights": str(args.weights),
        "calibration_frames": len(calib_all),
        "untouched_verification_frames": len(verify_all),
        "changed_thresholds": changed,
        "thresholds": learned,
        "untouched_verification_overall": {
            "old_thresholds": summarize_overall(score_records(verify_all, CLASS_CONFIDENCE_THRESHOLDS)),
            "calibrated_thresholds": summarize_overall(score_records(verify_all, learned)),
        },
        "untouched_verification_by_suite": {
            tag: {
                "old_thresholds": summarize_overall(score_records(v_recs, CLASS_CONFIDENCE_THRESHOLDS)),
                "calibrated_thresholds": summarize_overall(score_records(v_recs, learned)),
            }
            for tag, v_recs in verify_by_suite.items()
        },
    }

    print("\n=== Out-of-Sample Generalization on 50% Untouched Verification Split ===", flush=True)
    for tag, res in report["untouched_verification_by_suite"].items():
        o = res["old_thresholds"]
        n = res["calibrated_thresholds"]
        print(
            f"  [{tag:<10}] Old: R={o['recall']*100:5.2f}% P={o['precision']*100:5.2f}% FP={o['fp']:4d}  ->  "
            f"Calibrated: R={n['recall']*100:5.2f}% P={n['precision']*100:5.2f}% FP={n['fp']:4d}",
            flush=True,
        )

    args.out_thresholds.parent.mkdir(parents=True, exist_ok=True)
    args.out_thresholds.write_text(json.dumps(learned, indent=2) + "\n", encoding="utf-8")
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote calibrated thresholds -> {args.out_thresholds} and report -> {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
