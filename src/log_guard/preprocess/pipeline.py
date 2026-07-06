"""Composable deterministic preprocessing pipeline for v0.4."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from loguru import logger

from log_guard.log_filter import filter_log_lines
from log_guard.log_filter import is_priority_line
from log_guard.preprocess.dedup import sliding_dedup_lines
from log_guard.preprocess.drain_profile import build_drain_profile, create_trained_miner
from log_guard.preprocess.facts_extract import extract_facts
from log_guard.preprocess.filter_aggressive import filter_aggressive_lines
from log_guard.preprocess.headroom_compress import compress_text
from log_guard.preprocess.masking import mask_lines
from log_guard.preprocess.path_prune import prune_paths
from log_guard.preprocess.rle import encode_rle
from log_guard.preprocess.semantic_cluster import select_centroids
from log_guard.preprocess.signature_only import signature_only
from log_guard.preprocess.traceback_graph import compact_tracebacks
from log_guard.preprocess.warn_err import extract_warn_err


def run_pipeline(lines: list[str], exp_cfg: dict) -> tuple[str, dict[str, Any]]:
    """Apply configured stages; return payload text and per-stage stats."""
    stages: list[str] = exp_cfg.get("stages", ["filter"])
    current = list(lines)
    stats: dict[str, Any] = {"input_lines": len(lines), "stages": {}}
    pre_miner = None
    profile = None

    if exp_cfg.get("use_drain_profile"):
        pre_miner, profile = create_trained_miner(exp_cfg)
        stats["drain_profile"] = {
            "n_lines": profile.n_lines,
            "n_clusters": profile.n_clusters,
            "top_templates": profile.top_templates[:10],
        }

    for stage in stages:
        if stage == "mask":
            current, ms = mask_lines(current)
            stats["stages"]["mask"] = asdict(ms)
        elif stage == "path_prune":
            current, ps = prune_paths(current)
            stats["stages"]["path_prune"] = asdict(ps)
        elif stage == "dedup":
            current, ds = sliding_dedup_lines(current)
            stats["stages"]["dedup"] = asdict(ds)
        elif stage == "filter":
            current, fs = filter_log_lines(current)
            stats["stages"]["filter"] = asdict(fs)
        elif stage == "filter_aggressive":
            current, afs = filter_aggressive_lines(current)
            stats["stages"]["filter_aggressive"] = asdict(afs)
        elif stage == "traceback_graph":
            current, ts = compact_tracebacks(current)
            stats["stages"]["traceback_graph"] = asdict(ts)
        elif stage == "signature_only":
            current, ss = signature_only(current)
            stats["stages"]["signature_only"] = asdict(ss)
        elif stage == "rle":
            current, rs, _ = encode_rle(
                current,
                exp_cfg=exp_cfg,
                pre_warmed_miner=pre_miner,
                sample_lines=exp_cfg.get("rle_sample_lines", 0),
            )
            stats["stages"]["rle"] = asdict(rs)
        elif stage == "semantic_centroids":
            current, cs = select_centroids(
                current,
                n_clusters=int(exp_cfg.get("semantic_n_clusters", 32)),
                per_cluster=int(exp_cfg.get("semantic_per_cluster", 2)),
                max_features=int(exp_cfg.get("semantic_max_features", 5000)),
            )
            stats["stages"]["semantic_centroids"] = asdict(cs)
        elif stage == "warn_err":
            current, ws = extract_warn_err(current)
            stats["stages"]["warn_err"] = asdict(ws)
        elif stage == "headroom":
            payload_before = "\n".join(current)
            payload_after, hs = compress_text(payload_before)
            # Replace the pipeline stream with compressed text lines.
            current = [ln for ln in payload_after.splitlines() if ln.strip()]
            stats["stages"]["headroom"] = asdict(hs)
        elif stage == "drain_profile_build":
            profile = build_drain_profile(exp_cfg=exp_cfg)
            stats["stages"]["drain_profile_build"] = {
                "n_lines": profile.n_lines,
                "n_clusters": profile.n_clusters,
            }
        else:
            logger.warning("Unknown pipeline stage: {}", stage)

    stats["output_lines"] = len(current)
    stats["compression_ratio"] = round(len(current) / max(len(lines), 1), 4)

    if exp_cfg.get("payload_mode") == "warn_err":
        payload = "\n".join(current)
    elif exp_cfg.get("facts_first"):
        facts = extract_facts(lines)
        stats["facts"] = {
            "pass_rates": len(facts.pass_rates),
            "experiments": len(facts.experiments),
        }
        body = "\n".join(current)
        payload = f"{facts.yaml_text}\n\n---\n\n{body}"
    else:
        payload = "\n".join(current)

    if exp_cfg.get("append_priority_lines", False):
        priority = [ln for ln in lines if is_priority_line(ln)]
        stats["priority_appendix"] = {"n_lines": len(priority)}
        if priority:
            payload = f"{payload}\n\n---\n\n## Priority Appendix (verbatim lines)\n" + "\n".join(priority)

    stats["payload_chars"] = len(payload)
    logger.info(
        "Pipeline {} → {} lines, {} chars (ratio {})",
        stages,
        stats["output_lines"],
        stats["payload_chars"],
        stats["compression_ratio"],
    )
    return payload, stats
