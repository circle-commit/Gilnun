"""Unit tests for external multi-source dataset harvesting, selective pseudo-labeling, and per-prefix scoring."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_external_datasets as hed  # noqa: E402
import prepare_colab_finetune as pcf  # noqa: E402
from vision import evaluate_app  # noqa: E402


class ExternalDatasetsPipelineTests(unittest.TestCase):
    def test_semantic_label_mappings_preserve_korean_bus_stop_distinction(self) -> None:
        # Road "stop sign" must map to `traffic_sign` (교통 표지판), NEVER `stop` (버스 정류장).
        self.assertEqual(hed.COCO_NAME_TO_CLASS["stop sign"], "traffic_sign")
        self.assertEqual(hed.AVN_ID_MAP[3], "traffic_sign")
        self.assertEqual(hed.OID_MID_TO_CLASS["/m/02pv19"], "traffic_sign")
        self.assertEqual(hed.AVN_ID_MAP[0], "traffic_cone")
        self.assertEqual(hed.AVN_ID_MAP[1], "barricade")
        self.assertIsNone(hed.AVN_ID_MAP[2])  # barrel -> ignore
        self.assertEqual(hed.OID_MID_TO_CLASS["/m/0qmmr"], "wheelchair")
        self.assertEqual(hed.OID_MID_TO_CLASS["/m/0bjyj5"], "trash_bin")

    def test_target_guided_portrait_crop_captures_off_center_sidewalk_hazard(self) -> None:
        # Wide 1280x720 street image with a traffic cone near the right sidewalk (x=1080..1160)
        # and a car in the center lane (x=500..700).
        cone_id = hed.CLASS_TO_ID["traffic_cone"]
        car_id = hed.CLASS_TO_ID["car"]
        boxes = [
            (car_id, 500.0, 350.0, 700.0, 520.0),
            (cone_id, 1080.0, 420.0, 1160.0, 580.0),
        ]
        left, right = hed.compute_target_portrait_window(1280, 720, boxes, "sample_001")
        self.assertEqual(right - left, round(720 * 9 / 16))  # 405 px
        self.assertLessEqual(left, 1080)
        self.assertGreaterEqual(right, 1160)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hed.ensure_split_dirs(root)
            img = np.full((720, 1280, 3), 120, dtype=np.uint8)
            written_train = hed.write_sample(root, img, boxes, "train", "EXT_AVN_s1", make_portrait=True)
            self.assertEqual(written_train, 2)
            self.assertTrue((root / "images" / "train" / "EXT_AVN_s1.jpg").exists())
            self.assertTrue((root / "images" / "train" / "EXT_AVN_s1_PRT.jpg").exists())
            prt_lbl = (root / "labels" / "train" / "EXT_AVN_s1_PRT.txt").read_text(encoding="utf-8")
            self.assertIn(f"{cone_id} ", prt_lbl)

            # ext_test writes a single 9:16 portrait image directly centered on the priority hazard.
            written_test = hed.write_sample(root, img, boxes, "ext_test", "EXT_AVN_t1", make_portrait=True)
            self.assertEqual(written_test, 1)
            self.assertTrue((root / "images" / "ext_test" / "EXT_AVN_t1.jpg").exists())

    def test_selective_pseudo_labeling_blocks_exhaustive_and_korean_only_classes(self) -> None:
        teacher_31c = set(pcf.ALL_CLASSES)
        teacher_28c = set(pcf.BASE_CLASSES)

        # Indoor and pure hard negatives must never be pseudo-labeled.
        self.assertIsNone(pcf.blocked_pseudo_classes_for_stem("IN_avg2_01", teacher_31c))
        self.assertIsNone(pcf.blocked_pseudo_classes_for_stem("NEG_COCO_T_01", teacher_31c))

        # AI Hub 189 (`Bbox_*`) skips 28c teacher completely, and blocks all 28 base classes on 31c teacher.
        self.assertIsNone(pcf.blocked_pseudo_classes_for_stem("Bbox_0001_001", teacher_28c))
        bbox_blocked = pcf.blocked_pseudo_classes_for_stem("Bbox_0001_001", teacher_31c)
        self.assertIsNotNone(bbox_blocked)
        self.assertIn("person", bbox_blocked)
        self.assertNotIn("traffic_cone", bbox_blocked)

        # Foreign `EXT_BDD_*` blocks its 8 exhaustive classes + Korean-only classes, allowing `pole`/`traffic_cone`.
        bdd_blocked = pcf.blocked_pseudo_classes_for_stem("EXT_BDD_abc", teacher_31c)
        self.assertIsNotNone(bdd_blocked)
        for blocked in ("person", "car", "traffic_light", "stop", "kiosk", "movable_signage"):
            self.assertIn(blocked, bdd_blocked)
        for allowed in ("pole", "bollard", "traffic_cone", "trash_bin"):
            self.assertNotIn(allowed, bdd_blocked)

        # `EXT_TACO_*` blocks `trash` + Korean-only classes, allowing `person`/`pole`/`trash_bin`.
        taco_blocked = pcf.blocked_pseudo_classes_for_stem("EXT_TACO_001", teacher_31c)
        self.assertIn("trash", taco_blocked)
        self.assertIn("stop", taco_blocked)
        self.assertNotIn("person", taco_blocked)
        self.assertNotIn("trash_bin", taco_blocked)

    def test_evaluate_app_scored_by_prefix_isolates_partial_annotations(self) -> None:
        config = {
            "names": {0: "person", 28: "traffic_cone", 29: "trash"},
            "scored": ["person", "traffic_cone", "trash"],
            "scored_by_prefix": {
                "EXT_TACO_": ["trash"],
                "EXT_AVN_": ["traffic_cone"],
                "EXT_BDD_": ["person"],
            },
        }
        default_scored, prefix_scored, _ = evaluate_app.scoring_rules(config, {0, 28, 29})
        self.assertEqual(
            evaluate_app.active_scored_for_stem("EXT_TACO_batch_1_0001", default_scored, prefix_scored),
            {29},
        )
        self.assertEqual(
            evaluate_app.active_scored_for_stem("EXT_AVN_nuscenes_01", default_scored, prefix_scored),
            {28},
        )
        self.assertEqual(
            evaluate_app.active_scored_for_stem("EXT_BDD_night_01", default_scored, prefix_scored),
            {0},
        )
        self.assertEqual(
            evaluate_app.active_scored_for_stem("FP_other_01", default_scored, prefix_scored),
            {0, 28, 29},
        )


if __name__ == "__main__":
    unittest.main()
