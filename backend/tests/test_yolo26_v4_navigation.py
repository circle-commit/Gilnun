"""Unit tests for YOLO26m v4 34-class expansion (`crosswalk`, `door`, `stairs`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import calibrate_yolo26_thresholds as cal  # noqa: E402
import harvest_v4_navigation_delta as hv4  # noqa: E402
import prepare_colab_finetune as pcf  # noqa: E402
import vision.finetune as finetune  # noqa: E402


class TestYolo26V4NavigationExpansion(unittest.TestCase):
    def test_taxonomy_prefix_preserves_31_classes_and_appends_nav_v4(self) -> None:
        self.assertEqual(len(pcf.ALL_CLASSES), 31)
        self.assertEqual(len(pcf.ALL_34_CLASSES), 34)
        self.assertEqual(pcf.ALL_34_CLASSES[:31], pcf.ALL_CLASSES)
        self.assertEqual(pcf.ALL_34_CLASSES[31:], ["crosswalk", "door", "stairs"])
        self.assertEqual(pcf.ALL_34_CLASS_TO_ID["crosswalk"], 31)
        self.assertEqual(pcf.ALL_34_CLASS_TO_ID["door"], 32)
        self.assertEqual(pcf.ALL_34_CLASS_TO_ID["stairs"], 33)

    def test_yolo26_warmstart_expands_31_to_34_across_both_heads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base = YOLO("yolo26n.yaml")
            cfg = dict(base.model.yaml)
            cfg["nc"] = 31
            model_31 = DetectionModel(cfg, nc=31, verbose=False)
            model_31.names = dict(enumerate(pcf.ALL_CLASSES))
            with torch.no_grad():
                head = model_31.model[-1]
                head.cv3[0][-1].bias[9] = 4.25        # traffic_light
                head.one2one_cv3[0][-1].bias[9] = -3.5
                head.cv3[0][-1].bias[30] = 2.75       # trash_bin
                head.one2one_cv3[0][-1].bias[30] = -1.75

            src_pt = tmp / "yolo26n_31c.pt"
            torch.save(
                {"epoch": -1, "best_fitness": None, "model": model_31.half(), "ema": None, "updates": None, "optimizer": None, "train_args": {}, "date": None, "version": None},
                src_pt,
            )

            warm_pt = tmp / "yolo26n_34c_warmstart.pt"
            out_pt, added_new = finetune.build_warmstart_checkpoint(src_pt, pcf.ALL_34_CLASSES, warm_pt)
            self.assertEqual(out_pt, warm_pt)
            self.assertTrue(added_new)

            loaded_34 = YOLO(str(out_pt)).model.float()
            self.assertEqual(int(loaded_34.nc), 34)
            self.assertEqual(loaded_34.names[31], "crosswalk")
            self.assertEqual(loaded_34.names[32], "door")
            self.assertEqual(loaded_34.names[33], "stairs")

            dst_head = loaded_34.model[-1]
            self.assertAlmostEqual(float(dst_head.cv3[0][-1].bias[9].item()), 4.25, places=3)
            self.assertAlmostEqual(float(dst_head.one2one_cv3[0][-1].bias[9].item()), -3.5, places=3)
            self.assertAlmostEqual(float(dst_head.cv3[0][-1].bias[30].item()), 2.75, places=3)
            self.assertAlmostEqual(float(dst_head.one2one_cv3[0][-1].bias[30].item()), -1.75, places=3)
            # New classes 31..33 retain negative YOLO prior biases (< -2.0) so initial p(obj) stays low.
            for new_idx in (31, 32, 33):
                self.assertLess(float(dst_head.cv3[0][-1].bias[new_idx].item()), -2.0)
                self.assertLess(float(dst_head.one2one_cv3[0][-1].bias[new_idx].item()), -2.0)

    def test_rod_and_cdset_box_mappers_handle_containers_and_arrows(self) -> None:
        bboxes_yolo = [
            {"class_id": 1, "x_center": 0.5, "y_center": 0.5, "width": 0.9, "height": 0.9},   # Building -> SKIP
            {"class_id": 7, "x_center": 0.5, "y_center": 0.8, "width": 0.9, "height": 0.4},   # Road -> SKIP
            {"class_id": 11, "x_center": 0.2, "y_center": 0.8, "width": 0.1, "height": 0.1},  # Manhole -> None (ignore)
            {"class_id": 4, "x_center": 0.5, "y_center": 0.6, "width": 0.4, "height": 0.4},   # Stairs -> 33
            {"class_id": 14, "x_center": 0.5, "y_center": 0.85, "width": 0.7, "height": 0.2}, # Crosswalk -> 31
        ]
        mapped, present_nav = hv4.map_rod_yolo_boxes(bboxes_yolo, width=1000, height=1000)
        self.assertEqual(present_nav, {"crosswalk", "stairs"})
        self.assertEqual(len(mapped), 3)  # Manhole (None) + Stairs (33) + Crosswalk (31); Building & Road skipped!
        cids = [b[0] for b in mapped]
        self.assertEqual(cids, [None, 33, 31])

        cdset_lines = [
            "0 0.500000 0.750000 0.800000 0.250000",  # crosswalk -> 31
            "1 0.300000 0.650000 0.150000 0.150000",  # guide_arrows -> skipped
        ]
        cds_boxes = hv4.parse_cdset_yolo_lines(cdset_lines, width=800, height=600)
        self.assertEqual(len(cds_boxes), 1)
        self.assertEqual(cds_boxes[0][0], 31)

    def test_ext4_pseudo_blocking_and_nav_test_yaml_with_excluded_negs(self) -> None:
        teacher_31 = set(pcf.ALL_CLASSES)
        rod_blocked = pcf.blocked_pseudo_classes_for_stem("EXT4_ROD_tr_IMG_0100_PRT", teacher_31)
        assert rod_blocked is not None
        self.assertIn("stairs", rod_blocked)
        self.assertIn("crosswalk", rod_blocked)
        self.assertIn("person", rod_blocked)
        # ROD did NOT label `traffic_light` or `bollard`, so 31c teacher is allowed to fill them!
        self.assertNotIn("traffic_light", rod_blocked)
        self.assertNotIn("bollard", rod_blocked)
        self.assertIn("stop", rod_blocked)  # Korean-only bus stop blocked

        cds_blocked = pcf.blocked_pseudo_classes_for_stem("EXT4_CDS_01_0023", teacher_31)
        assert cds_blocked is not None
        self.assertIn("crosswalk", cds_blocked)
        self.assertIn("potted_plant", cds_blocked)  # foliage block on sparse crosswalk scenes
        self.assertNotIn("person", cds_blocked)
        self.assertNotIn("traffic_light", cds_blocked)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ds"
            for sp in ("train", "val", "nav_test"):
                (root / "images" / sp).mkdir(parents=True)
                (root / "labels" / sp).mkdir(parents=True)
                (root / "ignore" / sp).mkdir(parents=True)

            blank = np.zeros((64, 64, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", blank)
            self.assertTrue(ok)
            jpg = buf.tobytes()

            (root / "images" / "train" / "EXT4_OID_door01.jpg").write_bytes(jpg)
            (root / "labels" / "train" / "EXT4_OID_door01.txt").write_text("32 0.5 0.5 0.4 0.7\n", encoding="utf-8")

            (root / "images" / "train" / "NEG_COCO_T_room_with_unlabeled_door.jpg").write_bytes(jpg)
            (root / "labels" / "train" / "NEG_COCO_T_room_with_unlabeled_door.txt").write_text("", encoding="utf-8")

            (root / "images" / "train" / "NEG_COCO_T_clean_kitchen_counter.jpg").write_bytes(jpg)
            (root / "labels" / "train" / "NEG_COCO_T_clean_kitchen_counter.txt").write_text("", encoding="utf-8")

            (root / "images" / "val" / "V_01.jpg").write_bytes(jpg)
            (root / "labels" / "val" / "V_01.txt").write_text("", encoding="utf-8")

            (root / "images" / "nav_test" / "EXT4_ROD_te_01.jpg").write_bytes(jpg)
            (root / "labels" / "nav_test" / "EXT4_ROD_te_01.txt").write_text("31 0.5 0.8 0.8 0.2\n", encoding="utf-8")

            args = SimpleNamespace(
                output=root,
                repeat_threshold=0.05,
                max_repeat=8.0,
                neg_repeat=2.0,
                indoor_pos_repeat=1.5,
                boost_class=["door=3.0"],
                hard_mine_weights=None,
                val_images=10,
                seed=42,
            )
            norm_map = pcf.build_fp_category_map([], include_new_classes=True)
            pcf.write_lists_and_configs(
                args,
                pcf.ALL_34_CLASSES,
                norm_map,
                excluded_neg_stems={"NEG_COCO_T_room_with_unlabeled_door"},
            )

            balanced = (root / "train_balanced.txt").read_text(encoding="utf-8")
            self.assertIn("EXT4_OID_door01.jpg", balanced)
            self.assertIn("NEG_COCO_T_clean_kitchen_counter.jpg", balanced)
            self.assertNotIn("NEG_COCO_T_room_with_unlabeled_door.jpg", balanced)

            nav_cfg = yaml.safe_load((root / "data_nav_test.yaml").read_text(encoding="utf-8"))
            self.assertEqual(len(nav_cfg["names"]), 34)
            self.assertIn("crosswalk", nav_cfg["scored_by_prefix"]["EXT4_CDS_"])
            self.assertIn("door", nav_cfg["scored_by_prefix"]["EXT4_OID_"])
            self.assertIn("stairs", nav_cfg["scored_by_prefix"]["EXT4_ROD_"])

    def test_crosswalk_threshold_calibration_enforces_indoor_stripe_guard(self) -> None:
        # Outdoor `nav34` crosswalks have conf=0.28, while an indoor striped rug in `indoor` triggers conf=0.21!
        # `OUTDOOR_ONLY_INDOOR_GUARD` must pick t in [0.22, 0.28] so outdoor crosswalks hit 100% recall with 0 indoor FPs!
        calib_records = [
            {
                "stem": f"nav_{i}",
                "suite": "nav34",
                "labels": [("crosswalk", [10.0, 200.0, 500.0, 380.0])],
                "cut_off": [],
                "ignored": [],
                "preds": [("crosswalk", "crosswalk", 0.28, [12.0, 202.0, 498.0, 378.0])],
            }
            for i in range(10)
        ] + [
            {
                "stem": f"in_rug_{i}",
                "suite": "indoor",
                "labels": [],
                "cut_off": [],
                "ignored": [],
                "preds": [("crosswalk", "crosswalk", 0.21, [40.0, 300.0, 420.0, 450.0])],
            }
            for i in range(5)
        ]
        learned = cal.fit_calibrated_thresholds(calib_records, ["crosswalk"], {"crosswalk": 0.35})
        self.assertGreaterEqual(learned["crosswalk"], 0.22)
        self.assertLessEqual(learned["crosswalk"], 0.28)


if __name__ == "__main__":
    unittest.main()
