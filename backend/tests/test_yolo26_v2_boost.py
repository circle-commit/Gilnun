"""Unit tests for YOLO26m v2 weak-class harvesting, hard-mining repeat boosts, and leak-free threshold calibration."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import calibrate_yolo26_thresholds as cal  # noqa: E402
import harvest_v3_night_indoor_delta as hv3  # noqa: E402
import harvest_weak_delta as hwd  # noqa: E402
import prepare_colab_finetune as pcf  # noqa: E402


class TestYolo26V2BoostPipeline(unittest.TestCase):
    def test_extw_prefixes_enforce_exhaustive_and_korean_only_blocks(self) -> None:
        teacher_31 = set(pcf.ALL_CLASSES)
        avn_blocked = pcf.blocked_pseudo_classes_for_stem("EXTW_AVN_scene01_004", teacher_31)
        self.assertIsNotNone(avn_blocked)
        assert avn_blocked is not None
        self.assertIn("traffic_cone", avn_blocked)
        self.assertIn("barricade", avn_blocked)
        self.assertIn("stop", avn_blocked)
        self.assertNotIn("person", avn_blocked)

        oid_blocked = pcf.blocked_pseudo_classes_for_stem(
            "EXTW_OID_abc123_PRT", teacher_31, present_gt_names={"scooter", "potted_plant"}
        )
        self.assertIsNotNone(oid_blocked)
        assert oid_blocked is not None
        self.assertIn("scooter", oid_blocked)
        self.assertIn("potted_plant", oid_blocked)
        self.assertIn("movable_signage", oid_blocked)

    def test_boost_class_indoor_pos_and_hard_mining_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ds"
            for sp in ("train", "val"):
                (root / "images" / sp).mkdir(parents=True)
                (root / "labels" / sp).mkdir(parents=True)
                (root / "ignore" / sp).mkdir(parents=True)

            blank = np.zeros((64, 64, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", blank)
            self.assertTrue(ok)
            jpg_bytes = buf.tobytes()

            plant_id = pcf.CLASS_TO_ID["potted_plant"]
            cone_id = pcf.CLASS_TO_ID["traffic_cone"]

            # 1) Positive indoor potted_plant frame (`IN_plant_01`) + marked as hard_fn
            (root / "images" / "train" / "IN_plant_01.jpg").write_bytes(jpg_bytes)
            (root / "labels" / "train" / "IN_plant_01.txt").write_text(f"{plant_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8")

            # 2) Weak traffic_cone frame (`EXTW_AVN_cone_01`)
            (root / "images" / "train" / "EXTW_AVN_cone_01.jpg").write_bytes(jpg_bytes)
            (root / "labels" / "train" / "EXTW_AVN_cone_01.txt").write_text(f"{cone_id} 0.5 0.5 0.2 0.3\n", encoding="utf-8")

            # 3) Empty negative frame (`NEG_COCO_V_01`) marked as hard_fp
            (root / "images" / "train" / "NEG_COCO_V_01.jpg").write_bytes(jpg_bytes)
            (root / "labels" / "train" / "NEG_COCO_V_01.txt").write_text("", encoding="utf-8")

            (root / "images" / "val" / "V_01.jpg").write_bytes(jpg_bytes)
            (root / "labels" / "val" / "V_01.txt").write_text("", encoding="utf-8")

            fake_weights = Path(tmpdir) / "yolo26m_31c_v1" / "weights" / "best.pt"
            fake_weights.parent.mkdir(parents=True)
            fake_weights.write_bytes(b"placeholder")
            (root / ".hard_mined_yolo26m_31c_v1.json").write_text(
                json.dumps({"hard_fn": ["IN_plant_01"], "hard_fp": ["NEG_COCO_V_01"]}),
                encoding="utf-8",
            )

            args = SimpleNamespace(
                output=root,
                repeat_threshold=0.01,
                max_repeat=10.0,
                neg_repeat=1.5,
                indoor_pos_repeat=3.0,
                boost_class=["traffic_cone=4.0"],
                hard_mine_weights=fake_weights,
                val_images=10,
                seed=42,
            )
            norm_map = pcf.build_fp_category_map([], include_new_classes=True)
            pcf.write_lists_and_configs(args, pcf.ALL_CLASSES, norm_map)

            lines = (root / "train_balanced.txt").read_text(encoding="utf-8").splitlines()
            # IN_plant_01 gets indoor_pos_repeat=3.0 * 1.75 (hard_fn) = 5.25 -> 5 or 6 entries!
            in_cnt = sum(1 for ln in lines if "IN_plant_01.jpg" in ln)
            cone_cnt = sum(1 for ln in lines if "EXTW_AVN_cone_01.jpg" in ln)
            neg_cnt = sum(1 for ln in lines if "NEG_COCO_V_01.jpg" in ln)
            self.assertIn(in_cnt, {5, 6})
            self.assertEqual(cone_cnt, 4)
            # NEG_COCO_V_01 gets neg_repeat=1.5 * 2.25 (hard_fp) = 3.375 -> 3 or 4 entries!
            self.assertIn(neg_cnt, {3, 4})

    def test_collect_existing_source_ids_prevents_cross_split_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ds"
            for sp in ("train", "val", "ext_test"):
                (root / "images" / sp).mkdir(parents=True)
            (root / "images" / "ext_test" / "EXT_AVN_valscene99.jpg").write_bytes(b"x")
            (root / "images" / "val" / "EXT_OID_oidval77_PRT.jpg").write_bytes(b"x")
            (root / "images" / "train" / "NEG_COCO_T_000000123456.jpg").write_bytes(b"x")
            (root / "images" / "train" / "EXT_TACO_batch1_003_PRT.jpg").write_bytes(b"x")

            seen = hwd.collect_existing_source_ids(root)
            self.assertIn("valscene99", seen["avn"])
            self.assertIn("oidval77", seen["oid"])
            self.assertIn("000000123456", seen["coco"])
            self.assertIn("batch1_003", seen["taco_prt"])

    def test_threshold_calibrator_recovers_cone_recall_and_blocks_indoor_hallucination(self) -> None:
        # 10 outdoor calibration records where true `traffic_cone` boxes have score=0.23 (missed at old t=0.32),
        # plus 5 indoor calibration records where a bogus `traffic_cone` has score=0.19!
        # The calibrator must pick t in [0.20, 0.22] so outdoor cones are recovered while indoor FP stays 0!
        calib_records = []
        for i in range(10):
            calib_records.append({
                "stem": f"ext_{i}",
                "suite": "ext",
                "labels": [("traffic_cone", [10.0, 10.0, 80.0, 120.0])],
                "cut_off": [],
                "ignored": [],
                "preds": [("traffic_cone", "traffic_cone", 0.23, [12.0, 11.0, 79.0, 118.0])],
            })
        for i in range(5):
            calib_records.append({
                "stem": f"in_{i}",
                "suite": "indoor",
                "labels": [],
                "cut_off": [],
                "ignored": [],
                "preds": [("traffic_cone", "traffic_cone", 0.19, [20.0, 20.0, 90.0, 140.0])],
            })

        base_t = {"traffic_cone": 0.32}
        learned = cal.fit_calibrated_thresholds(calib_records, ["traffic_cone"], base_t)
        self.assertGreaterEqual(learned["traffic_cone"], 0.20)
        self.assertLessEqual(learned["traffic_cone"], 0.22)

    def test_v3_blocks_foliage_pseudo_labels_and_prevents_leakage(self) -> None:
        teacher_31 = set(pcf.ALL_CLASSES)
        # Non-exhaustive OID / TACO images must block foliage/clutter classes (`potted_plant`, `dog`, `table`, `chair`)
        oid_v3_blocked = pcf.blocked_pseudo_classes_for_stem(
            "EXT3_OID_roombin01_PRT", teacher_31, present_gt_names={"trash_bin"}
        )
        assert oid_v3_blocked is not None
        self.assertIn("potted_plant", oid_v3_blocked)
        self.assertIn("dog", oid_v3_blocked)
        self.assertIn("trash_bin", oid_v3_blocked)

        taco_blocked = pcf.blocked_pseudo_classes_for_stem("EXT_TACO_street02", teacher_31)
        assert taco_blocked is not None
        self.assertIn("potted_plant", taco_blocked)
        self.assertIn("trash", taco_blocked)

        # EXT3_BDD_ and EXT3_COCO_ enforce exhaustive human-label protection
        bdd_v3_blocked = pcf.blocked_pseudo_classes_for_stem("EXT3_BDD_night99_PRT", teacher_31)
        assert bdd_v3_blocked is not None
        self.assertIn("traffic_light", bdd_v3_blocked)
        self.assertIn("truck", bdd_v3_blocked)
        self.assertIn("stop", bdd_v3_blocked)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ds"
            for sp in ("train", "val", "ext_test", "indoor_test"):
                (root / "images" / sp).mkdir(parents=True)
            (root / "images" / "ext_test" / "EXT_BDD_nighttest01.jpg").write_bytes(b"x")
            (root / "images" / "train" / "EXTW_COCO_000000999888_PRT.jpg").write_bytes(b"x")
            (root / "images" / "val" / "EXT_OID_oidval11.jpg").write_bytes(b"x")

            seen = hv3.collect_existing_v3_source_ids(root)
            self.assertIn("nighttest01", seen["bdd"])
            self.assertIn("000000999888", seen["coco"])
            self.assertIn("oidval11", seen["oid"])


if __name__ == "__main__":
    unittest.main()
