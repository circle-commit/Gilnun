"""Generate PyTorch reference detections for the on-device detector test.

The Swift test runs the Core ML model on the same portrait crops and checks that
it finds the same objects as the original PyTorch checkpoint.

Run from the repository root (requires ultralytics):
    python frontend/IOS_Swift/Tests/make_detector_golden.py
After retraining, pass the new checkpoint:
    python frontend/IOS_Swift/Tests/make_detector_golden.py --weights runs/sidewalk/yolo11m_sidewalk/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision.thresholds import NMS_CONFIDENCE_THRESHOLD, minimum_confidence  # noqa: E402

WEIGHTS = REPO_ROOT / "runs/sidewalk/yolo26m_34c_v4/weights/best.pt"
IMAGES_DIR = REPO_ROOT / "test_images"
OUTPUT = Path(__file__).resolve().parent / "detector_golden.json"

# Same thresholds the app passes to the Core ML / ONNX pipelines.
IOU_THRESHOLD = 0.5
MAX_DETECTIONS = 20
HEAVY_VEHICLE_LABELS = {"car", "truck", "bus"}


def _box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter_area(a: list[float], b: list[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def suppress_nested_duplicates(detections: list[dict]) -> list[dict]:
    """Mirror `ObjectDetector.suppressNestedDuplicates` in Swift so golden fixtures match on-device post-NMS."""

    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: float(d["confidence"]), reverse=True)
    kept: list[dict] = []
    for cand in ordered:
        c_box = cand["bbox"]
        c_area = _box_area(c_box)
        if c_area <= 0:
            continue
        merged_idx = None
        for idx, ex in enumerate(kept):
            e_box = ex["bbox"]
            e_area = _box_area(e_box)
            if e_area <= 0:
                continue
            same_label = ex["label"] == cand["label"]
            both_heavy = ex["label"] in HEAVY_VEHICLE_LABELS and cand["label"] in HEAVY_VEHICLE_LABELS
            if not (same_label or both_heavy):
                continue
            inter = _inter_area(e_box, c_box)
            if inter <= 0:
                continue
            min_a = min(e_area, c_area)
            max_a = max(e_area, c_area)
            containment = inter / min_a
            if same_label:
                should_merge = containment >= 0.85 and (min_a / max_a) >= 0.25
            else:
                union = e_area + c_area - inter
                iou = inter / union if union > 0 else 0.0
                should_merge = containment >= 0.90 and iou >= 0.45
            if should_merge:
                merged_idx = idx
                break
        if merged_idx is not None:
            ex = kept[merged_idx]
            if float(cand["confidence"]) >= float(ex["confidence"]) * 0.70:
                e_box = ex["bbox"]
                kept[merged_idx] = {
                    **ex,
                    "bbox": [
                        round(min(e_box[0], c_box[0]), 2),
                        round(min(e_box[1], c_box[1]), 2),
                        round(max(e_box[2], c_box[2]), 2),
                        round(max(e_box[3], c_box[3]), 2),
                    ],
                }
        else:
            kept.append(cand)
    return kept


def portrait_crop_rect(width: int, height: int) -> tuple[int, int, int, int]:
    """Center crop to the 9:16 portrait aspect ratio of the app's camera frames."""

    crop_width = min(width, round(height * 9 / 16))
    left = (width - crop_width) // 2
    return left, 0, crop_width, height


def main() -> None:
    parser = argparse.ArgumentParser(description="Write PyTorch reference detections for the Swift detector test.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Checkpoint the app's Core ML model was exported from.")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Where to write the reference JSON.")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    cases = []

    for image_path in sorted(IMAGES_DIR.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        x, y, crop_width, crop_height = portrait_crop_rect(width, height)
        crop = np.ascontiguousarray(image[y : y + crop_height, x : x + crop_width])

        result = model.predict(
            source=crop,
            imgsz=960,
            conf=NMS_CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            max_det=100,
            device="cpu",
            verbose=False,
        )[0]

        raw_detections = [
            {
                "label": result.names[int(box.cls[0].item())],
                "confidence": round(float(box.conf[0].item()), 4),
                "bbox": [round(float(value), 2) for value in box.xyxy[0].tolist()],
            }
            for box in result.boxes
            if float(box.conf[0].item()) >= minimum_confidence(result.names[int(box.cls[0].item())])
        ]
        detections = suppress_nested_duplicates(raw_detections)[:MAX_DETECTIONS]
        cases.append(
            {
                "image": str(image_path.relative_to(REPO_ROOT)),
                "crop": [x, y, crop_width, crop_height],
                "detections": detections,
            }
        )

    args.out.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sum(len(case['detections']) for case in cases)} detections for {len(cases)} images to {args.out}")


if __name__ == "__main__":
    main()
