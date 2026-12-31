from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ingest_field_reports import ORDERED_CLASSES, ingest_reports  # noqa: E402


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


class IngestFieldReportsTests(unittest.TestCase):
    def test_ingests_tar_splits_fp_fn_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tar_path = tmp_path / "gilnun_field_reports_20261227_140000.tar"

            fp_manifest = {
                "formatVersion": 1,
                "reportID": "report-20261227-140001-aa11bb",
                "createdAtISO8601": "2026-12-27T14:00:01.000Z",
                "tag": "false_positive",
                "mode": "live",
                "appVersion": "1.0 (15)",
                "modelName": "yolo26m_31c_v3",
                "deviceModel": "iPhone17,2",
                "osVersion": "iOS 26.2",
                "latestSpokenGuide": "오른편으로 비켜 가세요",
                "latestFrameFile": "frame_latest.jpg",
                "yoloLabelFile": "frame_latest.txt",
                "contextFrameFiles": ["context_01.jpg"],
                "frames": [
                    {
                        "decision": {
                            "action": "bypassRight",
                            "tone": 2,
                            "reason": "hazard",
                            "subject": "화분",
                            "distanceMeters": 1.8,
                            "bypass": "right",
                        }
                    }
                ],
            }
            fn_manifest = {
                **fp_manifest,
                "reportID": "report-20261227-140115-cc22dd",
                "tag": "false_negative",
                "frames": [
                    {
                        "decision": {
                            "action": "proceed",
                            "tone": 0,
                            "reason": "clear",
                            "subject": None,
                            "distanceMeters": None,
                            "bypass": "straight",
                        }
                    }
                ],
            }

            with tarfile.open(tar_path, mode="w") as tar:
                _add_tar_bytes(
                    tar,
                    "report-20261227-140001-aa11bb/manifest.json",
                    json.dumps(fp_manifest, ensure_ascii=False).encode("utf-8"),
                )
                _add_tar_bytes(
                    tar,
                    "report-20261227-140001-aa11bb/frame_latest.jpg",
                    b"\xff\xd8\xff\xe0fake_fp_jpeg_bytes",
                )
                _add_tar_bytes(
                    tar,
                    "report-20261227-140001-aa11bb/frame_latest.txt",
                    b"16 0.500000 0.620000 0.180000 0.240000\n",
                )
                _add_tar_bytes(
                    tar,
                    "report-20261227-140001-aa11bb/context_01.jpg",
                    b"\xff\xd8\xff\xe0fake_ctx_jpeg_bytes",
                )
                # Unsafe path traversal entry must be ignored cleanly
                _add_tar_bytes(tar, "../evil.txt", b"blocked")

                _add_tar_bytes(
                    tar,
                    "report-20261227-140115-cc22dd/manifest.json",
                    json.dumps(fn_manifest, ensure_ascii=False).encode("utf-8"),
                )
                _add_tar_bytes(
                    tar,
                    "report-20261227-140115-cc22dd/frame_latest.jpg",
                    b"\xff\xd8\xff\xe0fake_fn_jpeg_bytes",
                )
                _add_tar_bytes(
                    tar,
                    "report-20261227-140115-cc22dd/frame_latest.txt",
                    b"",
                )

            out_dir = tmp_path / "staged"
            # Passing the same tar twice must deduplicate cleanly
            summary = ingest_reports([tar_path, tar_path], out_dir=out_dir, include_context=True)

            self.assertEqual(summary["totalIngested"], 2)
            self.assertEqual(summary["skippedDuplicates"], 2)
            self.assertEqual(summary["countsByTag"]["false_positive"], 1)
            self.assertEqual(summary["countsByTag"]["false_negative"], 1)
            self.assertEqual(summary["topSubjectsByTag"]["false_positive"]["화분"], 1)
            self.assertEqual(len(ORDERED_CLASSES), 34)
            self.assertEqual(ORDERED_CLASSES[31:], ["crosswalk", "door", "stairs"])

            fp_stem = "FIELD_FP_report-20261227-140001-aa11bb"
            self.assertTrue((out_dir / "false_positive" / "images" / f"{fp_stem}.jpg").is_file())
            self.assertEqual(
                (out_dir / "false_positive" / "predicted_labels" / f"{fp_stem}.txt").read_text(encoding="utf-8"),
                "16 0.500000 0.620000 0.180000 0.240000\n",
            )
            self.assertTrue((out_dir / "false_positive" / "context" / fp_stem / "context_01.jpg").is_file())
            self.assertFalse((tmp_path / "evil.txt").exists())


if __name__ == "__main__":
    unittest.main()
