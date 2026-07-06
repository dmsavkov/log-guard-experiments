import json
import re
import time
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

_client: genai.Client | None = None

# Default judge: Gemma with high thinking per v0.2 spec.
DEFAULT_JUDGE_MODEL = "gemma-4-31b-it"
DEFAULT_JUDGE_THINKING_LEVEL = "high"


def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client()
        logger.debug("Initialized google-genai client")
    return _client


def _extract_tokens(response: types.GenerateContentResponse) -> dict[str, int | None]:
    usage = response.usage_metadata
    if usage is None:
        return {"prompt_tokens": None, "candidates_tokens": None, "total_tokens": None}
    return {
        "prompt_tokens": usage.prompt_token_count,
        "candidates_tokens": usage.candidates_token_count,
        "total_tokens": usage.total_token_count,
    }


def _extract_json_text(raw: str) -> str:
    """Pull JSON object from raw model output (handles fences / thought parts)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def generate_text(
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    max_retries: int = 3,
    thinking_level: str | None = None,
) -> tuple[str, dict[str, int | None], float]:
    """Plain-text generation. Returns text, token usage, elapsed_ms."""
    client = get_client()
    last_error: Exception | None = None
    config_kwargs: dict = {"system_instruction": system, "temperature": temperature}
    if thinking_level:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            text = response.text or ""
            if not text.strip():
                raise ValueError("Empty model response")
            return text, _extract_tokens(response), elapsed_ms
        except Exception as exc:
            last_error = exc
            logger.warning("generate_text attempt {}/{} failed: {}", attempt, max_retries, exc)
    raise RuntimeError(f"generate_text failed after {max_retries} retries") from last_error


def generate_json(
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    temperature: float = 0.0,
    max_retries: int = 3,
    raw_save_path: str | None = None,
    thinking_level: str | None = None,
) -> tuple[T, dict[str, int | None], float]:
    """JSON-mode generation with Pydantic validation."""
    client = get_client()
    last_error: Exception | None = None
    config_kwargs: dict = {
        "system_instruction": system,
        "temperature": temperature,
        "response_mime_type": "application/json",
        "response_schema": schema,
    }
    if thinking_level:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            raw = response.text or ""
            if raw_save_path:
                with open(raw_save_path, "w", encoding="utf-8") as f:
                    f.write(raw)
            try:
                parsed = schema.model_validate_json(raw)
            except ValidationError:
                parsed = schema.model_validate_json(_extract_json_text(raw))
            return parsed, _extract_tokens(response), elapsed_ms
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            logger.warning("generate_json parse attempt {}/{} failed: {}", attempt, max_retries, exc)
        except Exception as exc:
            last_error = exc
            logger.warning("generate_json attempt {}/{} failed: {}", attempt, max_retries, exc)
    raise RuntimeError(f"generate_json failed after {max_retries} retries") from last_error
