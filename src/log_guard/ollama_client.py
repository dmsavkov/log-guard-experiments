"""Local Ollama client — HTTP API with CLI stdin fallback.

On Windows, an open interactive `ollama` REPL session often makes /api/chat return
503 (empty body) while `ollama run <model>` with stdin still works.
"""

import os
import re
import subprocess
import time

import httpx
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# Set OLLAMA_PREFER_CLI=1 to skip HTTP (useful when REPL blocks the API).
PREFER_CLI = os.getenv("OLLAMA_PREFER_CLI", "").lower() in ("1", "true", "yes")

_ANSI = re.compile(r"\x1b\[[0-9?0-9;]*[a-zA-Z]|\[\?2026[hl]|\[\?25[hl]")


def _format_prompt(system: str, user: str) -> str:
    if system.strip():
        return f"{system.strip()}\n\n{user}"
    return user


def _clean_output(text: str) -> str:
    return _ANSI.sub("", text).strip()


def _via_api(
    *,
    base: str,
    model: str,
    system: str,
    user: str,
    temperature: float,
    timeout: float,
    num_ctx: int | None = None,
) -> tuple[str, dict[str, int | None], float]:
    url = f"{base.rstrip('/')}/api/chat"
    options: dict[str, float | int] = {"temperature": temperature}
    # Raise context window above Ollama defaults; many small models default to 2048–4096.
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": options,
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    text = data.get("message", {}).get("content", "")
    tokens = {
        "prompt_tokens": data.get("prompt_eval_count"),
        "candidates_tokens": data.get("eval_count"),
        "total_tokens": (
            (data.get("prompt_eval_count") or 0) + (data.get("eval_count") or 0)
            if data.get("prompt_eval_count") is not None
            else None
        ),
    }
    return text, tokens, elapsed_ms


def _via_cli(
    *,
    model: str,
    system: str,
    user: str,
    timeout: float,
) -> tuple[str, dict[str, int | None], float]:
    prompt = _format_prompt(system, user)
    t0 = time.perf_counter()
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if result.returncode != 0:
        err = _clean_output(result.stderr or result.stdout or "unknown error")
        raise RuntimeError(f"ollama run {model} failed (code {result.returncode}): {err[:500]}")
    text = _clean_output(result.stdout)
    if not text:
        raise ValueError(f"Empty CLI response from ollama run {model}")
    # CLI path does not expose token counts.
    tokens: dict[str, int | None] = {
        "prompt_tokens": None,
        "candidates_tokens": None,
        "total_tokens": None,
        "estimated_input_words": len(prompt.split()),
        "estimated_output_words": len(text.split()),
    }
    return text, tokens, elapsed_ms


def generate_text(
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    host: str | None = None,
    timeout: float = 600.0,
    max_api_retries: int = 2,
    num_ctx: int | None = None,
) -> tuple[str, dict[str, int | None], float]:
    """Generate via Ollama HTTP; fall back to `ollama run` stdin on 503."""
    base = host or DEFAULT_OLLAMA_HOST
    last_error: Exception | None = None

    if not PREFER_CLI:
        for attempt in range(1, max_api_retries + 1):
            try:
                text, tokens, elapsed_ms = _via_api(
                    base=base,
                    model=model,
                    system=system,
                    user=user,
                    temperature=temperature,
                    timeout=timeout,
                    num_ctx=num_ctx,
                )
                if not text.strip():
                    raise ValueError("Empty API response")
                logger.debug("Ollama API {} — {} ms", model, int(elapsed_ms))
                return text, {**tokens, "backend": "api"}, elapsed_ms
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code == 503:
                    logger.warning(
                        "Ollama API 503 (attempt {}/{}). "
                        "Interactive REPL may be blocking HTTP — will try CLI fallback.",
                        attempt,
                        max_api_retries,
                    )
                    time.sleep(min(2 * attempt, 5))
                    continue
                raise
            except Exception as exc:
                last_error = exc
                logger.warning("Ollama API attempt {}/{} failed: {}", attempt, max_api_retries, exc)
                time.sleep(1)

    if num_ctx is not None:
        logger.warning(
            "Ollama CLI fallback for {} ignores num_ctx={}; prefer HTTP API or close interactive REPL",
            model,
            num_ctx,
        )
    logger.info("Using Ollama CLI fallback for {} ({} chars)", model, len(user))
    text, tokens, elapsed_ms = _via_cli(model=model, system=system, user=user, timeout=timeout)
    logger.debug("Ollama CLI {} — {} ms", model, int(elapsed_ms))
    return text, {**tokens, "backend": "cli"}, elapsed_ms
