"""On-demand multimodal scene description service for Gilnun ("길게 눌러 장면 질문하기").

Calls the Gemini Interactions v1 API (`POST https://generativelanguage.googleapis.com/v1/interactions`)
with `store=False` (privacy-by-default: user camera snapshots are not retained) and enforces
per-device and global daily free-tier quotas when using the server's `GEMINI_API_KEY`.
Users who supply their own personal API key (`BYOK` via `X-User-Gemini-Key`) bypass the server
quota and run against their own Google AI Studio free/paid quota at zero cost to the developer.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import threading
import urllib.error
import urllib.request


DEFAULT_GEMINI_MODEL = os.getenv("SCENE_QA_MODEL", "gemini-3.5-flash-lite")
INTERACTIONS_V1_URL = "https://generativelanguage.googleapis.com/v1/interactions"

DEFAULT_DAILY_FREE_LIMIT = int(os.getenv("SCENE_QA_DAILY_LIMIT", "15"))
DEFAULT_GLOBAL_DAILY_LIMIT = int(os.getenv("SCENE_QA_GLOBAL_DAILY_LIMIT", "500"))

SCENE_QA_SYSTEM_INSTRUCTION = (
    "당신은 시각장애인과 저시력 보행자를 돕는 한국어 시각 보조 AI '길눈'입니다. "
    "사용자가 스마트폰 카메라로 비춘 전방 사진을 보고 다음 원칙에 따라 안내하세요:\n"
    "1. 보행 안전과 이동에 가장 중요한 정보(정면·왼쪽·오른쪽 방향, 대략적인 거리, 출입문·손잡이·계단·횡단보도·버스 번호·표지판/간판 핵심 글자·장애물)부터 말하세요.\n"
    "2. 음성(TTS)으로 즉시 듣기 좋게 2~3문장 이내의 짧고 자연스러운 한국어 존댓말(~있어요, ~보여요, ~주의해 주세요)로만 답하세요.\n"
    "3. 마크다운 기호(*, #, -, 번호 목록)나 '사진을 보니', '안녕하세요' 같은 불필요한 서두를 절대 쓰지 마세요."
)

DEFAULT_USER_PROMPT = "지금 내 앞에 무엇이 있고 어디로 가거나 무엇을 조심하면 좋을지 핵심만 알려줘."


class SceneQAError(Exception):
    """Structured error carrying an HTTP status code and Korean user-facing message."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    remaining: int
    limit: int
    reason: str | None = None


class DailyQuotaLimiter:
    """Thread-safe in-memory per-device and global daily request limiter."""

    def __init__(self, per_device_limit: int = DEFAULT_DAILY_FREE_LIMIT, global_limit: int = DEFAULT_GLOBAL_DAILY_LIMIT) -> None:
        self.per_device_limit = max(1, per_device_limit)
        self.global_limit = max(self.per_device_limit, global_limit)
        self._lock = threading.Lock()
        self._day_key: str = ""
        self._device_counts: dict[str, int] = {}
        self._global_count: int = 0

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _rollover_if_needed(self, today: str) -> None:
        if self._day_key != today:
            self._day_key = today
            self._device_counts.clear()
            self._global_count = 0

    def consume(self, device_key: str, today: str | None = None) -> QuotaDecision:
        day = today or self._today_utc()
        clean_key = (device_key or "anonymous").strip()[:128] or "anonymous"
        with self._lock:
            self._rollover_if_needed(day)
            used = self._device_counts.get(clean_key, 0)
            if used >= self.per_device_limit:
                return QuotaDecision(
                    allowed=False,
                    remaining=0,
                    limit=self.per_device_limit,
                    reason=(
                        f"오늘 기본 무료 AI 장면 설명 {self.per_device_limit}회를 모두 사용했어요. "
                        "설정에서 개인 Gemini API 키를 연결하면 횟수 제한 없이 계속 사용할 수 있어요."
                    ),
                )
            if self._global_count >= self.global_limit:
                return QuotaDecision(
                    allowed=False,
                    remaining=0,
                    limit=self.per_device_limit,
                    reason="오늘 서버 무료 제공 한도에 도달했어요. 설정에서 개인 Gemini API 키를 등록해 사용해 주세요.",
                )
            self._device_counts[clean_key] = used + 1
            self._global_count += 1
            return QuotaDecision(
                allowed=True,
                remaining=max(0, self.per_device_limit - (used + 1)),
                limit=self.per_device_limit,
            )

    def refund(self, device_key: str, today: str | None = None) -> None:
        """Refunds 1 quota unit when an upstream network/API error prevented answering."""

        day = today or self._today_utc()
        clean_key = (device_key or "anonymous").strip()[:128] or "anonymous"
        with self._lock:
            if self._day_key != day:
                return
            current = self._device_counts.get(clean_key, 0)
            if current > 0:
                self._device_counts[clean_key] = current - 1
            if self._global_count > 0:
                self._global_count -= 1


_DEFAULT_LIMITER = DailyQuotaLimiter()


def clean_spoken_korean(text: str) -> str:
    """Strip residual Markdown formatting so TTS reads cleanly without speaking symbols."""

    cleaned = re.sub(r"[*#`_~>]+", "", text or "")
    cleaned = re.sub(r"^\s*[-•\d]+\.?\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_interaction_output_text(payload: dict) -> str:
    """Extract final model text from a Gemini Interactions v1 JSON response."""

    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return clean_spoken_korean(direct)

    chunks: list[str] = []
    for step in payload.get("steps") or []:
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        step_texts = [
            item.get("text", "")
            for item in (step.get("content") or [])
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
        ]
        if step_texts:
            chunks = step_texts
    if not chunks:
        for item in payload.get("outputs") or []:
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                chunks.append(str(item["text"]))
    return clean_spoken_korean(" ".join(chunks))


def build_interaction_request_body(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    question: str | None = None,
    detector_hint: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict:
    prompt_parts = []
    if detector_hint and detector_hint.strip():
        prompt_parts.append(f"[온디바이스 센서 참고 정보: {detector_hint.strip()}]")
    user_q = (question or "").strip() or DEFAULT_USER_PROMPT
    prompt_parts.append(user_q)

    return {
        "model": model,
        "system_instruction": SCENE_QA_SYSTEM_INSTRUCTION,
        "store": False,
        "input": [
            {
                "type": "image",
                "data": base64.b64encode(image_bytes).decode("ascii"),
                "mime_type": mime_type or "image/jpeg",
            },
            {
                "type": "text",
                "text": "\n".join(prompt_parts),
            },
        ],
    }


def call_gemini_interactions(
    api_key: str,
    body: dict,
    timeout_sec: float = 18.0,
    endpoint_url: str = INTERACTIONS_V1_URL,
) -> dict:
    raw_json = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=raw_json,
        method="POST",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": "2026-05-20",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if exc.code in (401, 403):
            raise SceneQAError(401, "Gemini API 키가 올바르지 않거나 권한이 없어요. 설정에서 API 키를 확인해 주세요.") from exc
        if exc.code == 429:
            raise SceneQAError(429, "AI 요청이 잠시 몰렸어요. 몇 초 뒤에 다시 길게 눌러 주세요.") from exc
        raise SceneQAError(502, f"AI 장면 설명 서버 응답 오류가 발생했어요 ({exc.code}).") from exc
    except Exception as exc:
        raise SceneQAError(504, "네트워크 연결이 불안정해 AI 장면 설명을 가져오지 못했어요.") from exc


def describe_scene(
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    question: str | None = None,
    detector_hint: str | None = None,
    device_id: str | None = None,
    user_api_key: str | None = None,
    server_api_key: str | None = None,
    model: str | None = None,
    limiter: DailyQuotaLimiter | None = None,
    transport=call_gemini_interactions,
) -> dict:
    """Describe a camera snapshot using either the user's BYOK Gemini key or the server's free-tier key."""

    if not image_bytes:
        raise SceneQAError(400, "전송된 카메라 이미지가 비어 있어요.")

    clean_user_key = (user_api_key or "").strip()
    clean_server_key = (server_api_key if server_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    chosen_model = (model or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    quota_limiter = limiter or _DEFAULT_LIMITER

    using_byok = bool(clean_user_key)
    active_key = clean_user_key if using_byok else clean_server_key
    if not active_key:
        raise SceneQAError(
            503,
            "서버에 기본 Gemini API 키가 설정되지 않았어요. 앱 설정에서 개인 Gemini API 키를 입력해 주세요.",
        )

    quota: QuotaDecision | None = None
    if not using_byok:
        quota = quota_limiter.consume(device_id or "anonymous")
        if not quota.allowed:
            raise SceneQAError(429, quota.reason or "일일 무료 한도를 초과했어요.")

    body = build_interaction_request_body(
        image_bytes=image_bytes,
        mime_type=mime_type,
        question=question,
        detector_hint=detector_hint,
        model=chosen_model,
    )
    try:
        payload = transport(active_key, body)
    except Exception:
        if not using_byok:
            quota_limiter.refund(device_id or "anonymous")
        raise

    answer = extract_interaction_output_text(payload)
    if not answer:
        if not using_byok:
            quota_limiter.refund(device_id or "anonymous")
        raise SceneQAError(502, "AI가 장면 설명을 생성하지 못했어요. 다시 한 번 길게 눌러 주세요.")

    return {
        "answer": answer,
        "model": payload.get("model") or chosen_model,
        "source": "user_api_key" if using_byok else "server_free_tier",
        "remaining_daily_quota": None if using_byok else (quota.remaining if quota else None),
        "daily_limit": None if using_byok else (quota.limit if quota else None),
    }
