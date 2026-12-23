"""Unit tests for YOLO26 cross-architecture fine-tuning, evaluation modes, and export contracts."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import vision.evaluate_app as evaluate_app  # noqa: E402
import vision.finetune as finetune  # noqa: E402


COCO_80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

SIDEWALK_31_NAMES = [
    "person", "car", "truck", "bus", "bicycle", "motorcycle", "scooter", "wheelchair", "stroller",
    "traffic_light", "traffic_sign", "pole", "bollard", "bench", "tree_trunk", "movable_signage",
    "potted_plant", "parking_meter", "stop", "table", "barricade", "chair", "fire_hydrant", "kiosk",
    "carrier", "dog", "traffic_light_controller", "power_controller", "traffic_cone", "trash", "trash_bin",
]


def _save_dummy_yolo_ckpt(yaml_name: str, names: list[str], path: Path) -> Path:
    base = YOLO(yaml_name)
    cfg = dict(base.model.yaml)
    cfg["nc"] = len(names)
    model = DetectionModel(cfg, nc=len(names), verbose=False)
    model.names = dict(enumerate(names))
    torch.save(
        {
            "epoch": -1,
            "best_fitness": None,
            "model": model.half(),
            "ema": None,
            "updates": None,
            "optimizer": None,
            "train_args": {},
            "date": None,
            "version": None,
        },
        path,
    )
    return path


class TestYolo26Pipeline(unittest.TestCase):
    def test_is_auto_downloadable_weights(self) -> None:
        self.assertTrue(finetune.is_auto_downloadable_weights(Path("yolo26m.pt")))
        self.assertTrue(finetune.is_auto_downloadable_weights(Path("yolo11m.pt")))
        self.assertFalse(finetune.is_auto_downloadable_weights(Path("runs/sidewalk/yolo26m/weights/best.pt")))
        self.assertFalse(finetune.is_auto_downloadable_weights(Path("custom_model.pt")))

    def test_build_warmstart_cross_taxonomy_yolo26_80_to_31(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            coco_pt = _save_dummy_yolo_ckpt("yolo26n.yaml", COCO_80_NAMES, tmp / "yolo26n_coco80.pt")
            src_model = YOLO(str(coco_pt)).model.float()
            with torch.no_grad():
                # Stamp recognizable per-class markers into COCO 'dog' (idx 16) and space-named 'fire hydrant' (idx 10).
                src_head = src_model.model[-1]
                src_head.cv3[0][-1].bias[16] = 7.25
                src_head.one2one_cv3[0][-1].bias[16] = -4.5
                src_head.cv3[0][-1].bias[10] = 3.125
                src_head.one2one_cv3[0][-1].bias[10] = -2.75
            torch.save(
                {"epoch": -1, "best_fitness": None, "model": src_model.half(), "ema": None, "updates": None, "optimizer": None, "train_args": {}, "date": None, "version": None},
                coco_pt,
            )

            warm_pt = tmp / "warmstart.pt"
            out_pt, added_new = finetune.build_warmstart_checkpoint(
                coco_pt, SIDEWALK_31_NAMES, warm_pt
            )
            self.assertEqual(out_pt, warm_pt)
            self.assertFalse(added_new)

            # Verify Ultralytics native cls_remap transfers ALL 16 matching COCO classes (including space-named ones)
            # across both cv3 and one2one_cv3, while never mapping road 'stop sign' onto Korean bus 'stop'.
            aliased_model = YOLO(str(out_pt)).model.float()
            dst_cfg = dict(YOLO("yolo26n.yaml").model.yaml)
            dst_cfg["nc"] = len(SIDEWALK_31_NAMES)
            dst_model = DetectionModel(dst_cfg, nc=len(SIDEWALK_31_NAMES), verbose=False)
            dst_model.names = dict(enumerate(SIDEWALK_31_NAMES))
            dst_model.load(aliased_model, verbose=False)

            dog_target_idx = SIDEWALK_31_NAMES.index("dog")
            hydrant_target_idx = SIDEWALK_31_NAMES.index("fire_hydrant")
            dst_head = dst_model.model[-1]
            self.assertAlmostEqual(float(dst_head.cv3[0][-1].bias[dog_target_idx].item()), 7.25, places=3)
            self.assertAlmostEqual(float(dst_head.one2one_cv3[0][-1].bias[dog_target_idx].item()), -4.5, places=3)
            self.assertAlmostEqual(float(dst_head.cv3[0][-1].bias[hydrant_target_idx].item()), 3.125, places=3)
            self.assertAlmostEqual(float(dst_head.one2one_cv3[0][-1].bias[hydrant_target_idx].item()), -2.75, places=3)
            self.assertNotIn("stop", set(aliased_model.names.values()))

    def test_build_warmstart_prefix_expansion_28_to_31(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sw28_pt = _save_dummy_yolo_ckpt("yolo11n.yaml", SIDEWALK_31_NAMES[:28], tmp / "yolo11n_28c.pt")
            warm_pt = tmp / "warmstart_31c.pt"
            out_pt, added_new = finetune.build_warmstart_checkpoint(sw28_pt, SIDEWALK_31_NAMES, warm_pt)
            self.assertEqual(out_pt, warm_pt)
            self.assertTrue(added_new)
            loaded = YOLO(str(out_pt))
            self.assertEqual(int(loaded.model.nc), 31)

    def test_auto_batch_size_scales_for_yolo26(self) -> None:
        class FakeProps:
            def __init__(self, gib: float) -> None:
                self.total_memory = int(gib * (1024**3))

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_properties", return_value=FakeProps(79.3)),
            patch("torch.cuda.get_device_name", return_value="NVIDIA A100-SXM4-80GB"),
        ):
            b11 = finetune.auto_batch_size("0", imgsz=960, weights_hint="yolo11m_31c_v3/best.pt")
            b26 = finetune.auto_batch_size("0", imgsz=960, weights_hint="yolo26m.pt")
            self.assertEqual(b11, 56)
            self.assertEqual(b26, 48)

    def test_evaluate_app_parse_args_nms_free(self) -> None:
        with patch.object(sys, "argv", ["evaluate_app.py", "--nms-free", "--imgsz", "960"]):
            args = evaluate_app.parse_args()
            self.assertTrue(args.nms_free)
            self.assertEqual(args.imgsz, 960)


if __name__ == "__main__":
    unittest.main()
