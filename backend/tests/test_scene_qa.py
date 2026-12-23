"""Unit tests for the Gemini Interactions v1 scene description service & daily free quota limiter."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from services import scene_qa_service as sqa  # noqa: E402


class SceneQAServiceTests(unittest.TestCase):
    def test_request_body_follows_interactions_v1_privacy_and_current_model(self) -> None:
        body = sqa.build_interaction_request_body(
            b"\xff\xd8\xff\xe0fakejpeg",
            mime_type="image/jpeg",
            question="앞에 버스가 몇 번이야?",
            detector_hint="정면 버스 3.2m",
        )
        self.assertEqual(body["model"], "gemini-3.5-flash-lite")
        self.assertFalse(body["store"])
        self.assertIn("시각장애인", body["system_instruction"])
        self.assertEqual(body["input"][0]["type"], "image")
        self.assertEqual(body["input"][0]["mime_type"], "image/jpeg")
        self.assertEqual(body["input"][1]["type"], "text")
        self.assertIn("정면 버스 3.2m", body["input"][1]["text"])
        self.assertIn("앞에 버스가 몇 번이야?", body["input"][1]["text"])

    def test_extracts_trailing_model_output_and_strips_markdown(self) -> None:
        payload = {
            "id": "v1_abc",
            "status": "completed",
            "steps": [
                {"type": "thought", "signature": "sig", "summary": "thinking"},
                {
                    "type": "model_output",
                    "content": [
                        {"type": "text", "text": "**정면에 740번 저상버스**가 정차해 있어요.\n- 출입문이 열려 있으니 천천히 탑승해 주세요."}
                    ],
                },
            ],
        }
        text = sqa.extract_interaction_output_text(payload)
        self.assertEqual(text, "정면에 740번 저상버스가 정차해 있어요. 출입문이 열려 있으니 천천히 탑승해 주세요.")

    def test_server_free_tier_enforces_daily_quota_and_refunds_on_failure(self) -> None:
        limiter = sqa.DailyQuotaLimiter(per_device_limit=2, global_limit=10)
        seen_keys: list[str] = []

        def ok_transport(api_key: str, body: dict) -> dict:
            seen_keys.append(api_key)
            return {
                "model": body["model"],
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "정면 2미터 앞에 유리문이 있어요."}]}],
            }

        res1 = sqa.describe_scene(
            b"jpg", device_id="dev-1", server_api_key="srv-key", limiter=limiter, transport=ok_transport
        )
        self.assertEqual(res1["source"], "server_free_tier")
        self.assertEqual(res1["remaining_daily_quota"], 1)
        self.assertEqual(res1["daily_limit"], 2)

        def failing_transport(_api_key: str, _body: dict) -> dict:
            raise sqa.SceneQAError(504, "timeout")

        with self.assertRaises(sqa.SceneQAError):
            sqa.describe_scene(
                b"jpg", device_id="dev-1", server_api_key="srv-key", limiter=limiter, transport=failing_transport
            )

        # Failed upstream call refunded the second slot, so dev-1 still has 1 remaining call.
        res2 = sqa.describe_scene(
            b"jpg", device_id="dev-1", server_api_key="srv-key", limiter=limiter, transport=ok_transport
        )
        self.assertEqual(res2["remaining_daily_quota"], 0)

        # Third successful attempt on the same day is blocked with HTTP 429 + BYOK guidance.
        with self.assertRaises(sqa.SceneQAError) as ctx:
            sqa.describe_scene(
                b"jpg", device_id="dev-1", server_api_key="srv-key", limiter=limiter, transport=ok_transport
            )
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("개인 Gemini API 키", ctx.exception.message)

    def test_user_byok_bypasses_server_quota_even_without_server_key(self) -> None:
        limiter = sqa.DailyQuotaLimiter(per_device_limit=1, global_limit=1)

        def ok_transport(api_key: str, body: dict) -> dict:
            self.assertEqual(api_key, "AIzaSyUserPersonalKey")
            return {
                "model": body["model"],
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "오른쪽에 카페 출입문이 보여요."}]}],
            }

        for _ in range(3):
            res = sqa.describe_scene(
                b"jpg",
                device_id="dev-1",
                user_api_key="AIzaSyUserPersonalKey",
                server_api_key="",
                limiter=limiter,
                transport=ok_transport,
            )
            self.assertEqual(res["source"], "user_api_key")
            self.assertIsNone(res["remaining_daily_quota"])


if __name__ == "__main__":
    unittest.main()
