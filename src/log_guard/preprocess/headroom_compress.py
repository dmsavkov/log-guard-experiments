"""Headroom integration: LogCompressor (deterministic) + optional full compress() API."""

from __future__ import annotations

from dataclasses import dataclass

from headroom import CompressConfig, compress


@dataclass(frozen=True)
class HeadroomStats:
    input_chars: int
    output_chars: int
    compression_ratio: float
    profile: str
    target_ratio: float
    tokens_before: int | None = None
    tokens_after: int | None = None
    transforms_applied: tuple[str, ...] = ()
    compressor: str = "api"


@dataclass(frozen=True)
class HeadroomLogStats:
    input_chars: int
    output_chars: int
    compression_ratio: float
    original_line_count: int
    compressed_line_count: int
    format_detected: str
    compressor: str = "log_compressor"


def compress_log(text: str) -> tuple[str, HeadroomLogStats]:
    """Deterministic LogCompressor (pytest/cargo/generic build-log path).

    Headroom's high-level ``compress()`` often no-ops on syslog/Kaggle logs
    (``router:noop``) because ContentRouter classifies them as PLAIN_TEXT and
    Kompress is unavailable or declines. LogCompressor is the correct tool for
    raw log line streams per Headroom's BUILD_OUTPUT / LogFormat path.
    """
    from headroom.transforms.log_compressor import LogCompressor

    result = LogCompressor().compress(text)
    stats = HeadroomLogStats(
        input_chars=len(text),
        output_chars=len(result.compressed),
        compression_ratio=round(result.compression_ratio, 4),
        original_line_count=result.original_line_count,
        compressed_line_count=result.compressed_line_count,
        format_detected=result.format_detected.value,
    )
    return result.compressed, stats


def compress_text(
    text: str,
    *,
    profile: str = "agent-90",
    target_ratio: float = 0.3,
    min_tokens: int = 10,
    model: str = "gemini-3.1-flash-lite",
    mode: str = "auto",
) -> tuple[str, HeadroomStats]:
    """Compress text via Headroom.

    mode:
      - ``log``: LogCompressor only (recommended for log files).
      - ``api``: full Headroom compress() pipeline.
      - ``auto``: LogCompressor when input has >=3 newline-separated lines.
    """
    if mode == "log" or (mode == "auto" and text.count("\n") >= 2):
        compressed, log_stats = compress_log(text)
        return compressed, HeadroomStats(
            input_chars=log_stats.input_chars,
            output_chars=log_stats.output_chars,
            compression_ratio=log_stats.compression_ratio,
            profile="log_compressor",
            target_ratio=target_ratio,
            compressor="log_compressor",
            transforms_applied=(f"log:{log_stats.format_detected}",),
        )

    cfg = CompressConfig(
        compress_user_messages=True,
        protect_recent=0,
        protect_analysis_context=False,
        target_ratio=target_ratio,
        min_tokens_to_compress=min_tokens,
        savings_profile=profile,
    )
    result = compress([{"role": "user", "content": text}], model=model, config=cfg)
    messages = getattr(result, "messages", [])
    out = str(messages[-1].get("content", "")) if messages else text
    if not out:
        out = text
    ratio = result.compression_ratio if result.tokens_before else (
        1.0 - len(out) / max(len(text), 1)
    )
    return out, HeadroomStats(
        input_chars=len(text),
        output_chars=len(out),
        compression_ratio=round(float(ratio), 4),
        profile=profile,
        target_ratio=target_ratio,
        tokens_before=result.tokens_before or None,
        tokens_after=result.tokens_after or None,
        transforms_applied=tuple(result.transforms_applied),
        compressor="api",
    )


def compress_lines(
    lines: list[str],
    *,
    profile: str = "agent-90",
    target_ratio: float = 0.3,
    model: str = "gemini-3.1-flash-lite",
    mode: str = "auto",
) -> tuple[str, HeadroomStats]:
    return compress_text(
        "\n".join(lines),
        profile=profile,
        target_ratio=target_ratio,
        model=model,
        mode=mode,
    )
