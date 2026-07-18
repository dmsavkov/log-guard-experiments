"""Inner Gemini distill with Tenacity retries and API key rotation."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()

_clients: dict[str, genai.Client] = {}


def _api_keys() -> list[str]:
    keys: list[str] = []
    for name in ("GOOGLE_API_KEY", "GOOGLE_API_KEY2", "GEMINI_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def _is_retryable(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(code in msg for code in ("429", "500", "503", "400", "resource exhausted", "rate"))


def get_rotating_client(*, key_index: int = 0) -> tuple[genai.Client, int]:
    keys = _api_keys()
    if not keys:
        raise RuntimeError("No GOOGLE_API_KEY / GOOGLE_API_KEY2 in environment")
    idx = key_index % len(keys)
    key = keys[idx]
    if key not in _clients:
        # 10 min hard timeout — hung Gemini calls otherwise freeze the Harbor event loop.
        _clients[key] = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=600_000),
        )
        logger.debug("Initialized google-genai client (key slot {})", idx)
    return _clients[key], idx


def _extract_tokens(response: types.GenerateContentResponse) -> dict[str, int | None]:
    usage = response.usage_metadata
    if usage is None:
        return {"prompt_tokens": None, "candidates_tokens": None, "total_tokens": None}
    return {
        "prompt_tokens": usage.prompt_token_count,
        "candidates_tokens": usage.candidates_token_count,
        "total_tokens": usage.total_token_count,
    }


def distill_with_retries(
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    max_retries: int = 3,
    thinking_level: str | None = None,
) -> tuple[str, dict[str, int | None], float]:
    """Inner distillation for compress_terminal_stdout (preliminary: 3, main: 25 retries)."""
    key_slot = 0
    last_error: Exception | None = None

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        reraise=True,
    )
    def _call() -> tuple[str, dict[str, int | None], float]:
        nonlocal key_slot, last_error
        client, key_slot = get_rotating_client(key_index=key_slot)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": temperature,
        }
        if thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            last_error = exc
            if _is_retryable(exc):
                key_slot += 1
                logger.warning("Inner distill 429 — rotating API key slot {}", key_slot)
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = response.text or ""
        if not text.strip():
            raise ValueError("Empty distill response")
        return text, _extract_tokens(response), elapsed_ms

    try:
        return _call()
    except Exception as exc:
        raise RuntimeError(f"Inner distill failed after {max_retries} retries") from (last_error or exc)
