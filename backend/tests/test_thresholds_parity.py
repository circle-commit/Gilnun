from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services import guidance_message_service as gms  # noqa: E402
from services import vision_service  # noqa: E402
from vision.thresholds import (  # noqa: E402
    CLASS_CONFIDENCE_THRESHOLDS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    NMS_CONFIDENCE_THRESHOLD,
    minimum_confidence,
)


class PerClassThresholdsParityTest(unittest.TestCase):
    def test_covers_all_34_supported_classes(self) -> None:
        self.assertEqual(len(CLASS_CONFIDENCE_THRESHOLDS), 34)
        self.assertEqual(set(CLASS_CONFIDENCE_THRESHOLDS), set(vision_service.KOREAN_LABELS))
        self.assertAlmostEqual(NMS_CONFIDENCE_THRESHOLD, 0.18)
        self.assertAlmostEqual(minimum_confidence("bollard"), 0.18)
        self.assertAlmostEqual(minimum_confidence("trash_bin"), 0.24)
        self.assertAlmostEqual(minimum_confidence("pole"), 0.48)
        self.assertAlmostEqual(minimum_confidence("movable_signage"), 0.40)
        self.assertAlmostEqual(minimum_confidence("crosswalk"), 0.35)
        self.assertAlmostEqual(minimum_confidence("door"), 0.20)
        self.assertAlmostEqual(minimum_confidence("stairs"), 0.25)
        self.assertAlmostEqual(minimum_confidence("unknown_class"), DEFAULT_CONFIDENCE_THRESHOLD)

    def test_ios_and_android_threshold_tables_match_python(self) -> None:
        swift_src = (REPO_ROOT / "frontend/IOS_Swift/Gilnun/ObjectDetector.swift").read_text(encoding="utf-8")
        kotlin_src = (
            REPO_ROOT / "frontend/Android/app/src/main/java/com/kojingapla/glass/ObjectDetector.kt"
        ).read_text(encoding="utf-8")

        swift_pairs = {
            m.group(1): float(m.group(2))
            for m in re.finditer(r'"([a-z_]+)"\s*:\s*([0-9]+\.[0-9]+)', swift_src)
        }
        kotlin_pairs = {
            m.group(1): float(m.group(2))
            for m in re.finditer(r'"([a-z_]+)"\s+to\s+([0-9]+\.[0-9]+)', kotlin_src)
        }

        self.assertEqual(swift_pairs, CLASS_CONFIDENCE_THRESHOLDS)
        self.assertEqual(kotlin_pairs, CLASS_CONFIDENCE_THRESHOLDS)

    def test_speech_confidence_harmonized_with_31_classes(self) -> None:
        tracker = gms.GuidanceEventTracker()
        self.assertTrue(tracker._passes_speech_confidence({"label": "trash_bin", "confidence": 0.22}))
        self.assertTrue(tracker._passes_speech_confidence({"label": "traffic_cone", "confidence": 0.32}))
        self.assertTrue(tracker._passes_speech_confidence({"label": "bollard", "confidence": 0.30}))
        self.assertTrue(tracker._passes_speech_confidence({"label": "barricade", "confidence": 0.30}))
        self.assertFalse(tracker._passes_speech_confidence({"label": "pole", "confidence": 0.45}))
        self.assertFalse(tracker._passes_speech_confidence({"label": "trash", "confidence": 0.45}))
        self.assertFalse(tracker._passes_speech_confidence({"label": "carrier", "confidence": 0.45}))
        self.assertTrue(tracker._passes_speech_confidence({"label": "movable_signage", "confidence": 0.55}))


if __name__ == "__main__":
    unittest.main()
