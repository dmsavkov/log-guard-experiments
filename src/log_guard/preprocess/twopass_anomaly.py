"""Two-pass anomaly extraction: raw (pre-filter) + post-filter, merged with dedup."""

from __future__ import annotations

from dataclasses import dataclass

from log_guard.preprocess.warn_err import extract_warn_err


@dataclass(frozen=True)
class TwoPassAnomalyStats:
    pre_filter_lines: int
    post_filter_lines: int
    pre_anomalies: int
    post_anomalies: int
    merged_anomalies: int
    duplicates_dropped: int


def merge_twopass_anomalies(
    raw_lines: list[str],
    filtered_lines: list[str],
    *,
    normalize_signatures: bool = True,
    context_window: int = 2,
    extra_patterns: list[str] | None = None,
) -> tuple[list[str], TwoPassAnomalyStats]:
    pre, s_pre = extract_warn_err(
        raw_lines,
        normalize_signatures=normalize_signatures,
        context_window=context_window,
        extra_patterns=extra_patterns,
    )
    post, s_post = extract_warn_err(
        filtered_lines,
        normalize_signatures=normalize_signatures,
        context_window=context_window,
        extra_patterns=extra_patterns,
    )

    seen: set[str] = set()
    merged: list[str] = []
    for line in pre + post:
        if line in seen:
            continue
        seen.add(line)
        merged.append(line)

    return merged, TwoPassAnomalyStats(
        pre_filter_lines=len(raw_lines),
        post_filter_lines=len(filtered_lines),
        pre_anomalies=s_pre.output_lines,
        post_anomalies=s_post.output_lines,
        merged_anomalies=len(merged),
        duplicates_dropped=s_pre.output_lines + s_post.output_lines - len(merged),
    )
