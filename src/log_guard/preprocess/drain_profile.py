"""Mine Drain templates on sibling eval logs (1-9) for profiled compression."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from drain3.masking import MaskingInstruction
from loguru import logger

from log_guard.experiments.drain import mine_drain
from log_guard.log_prep import clean_log_content, strip_kaggle_header
from log_guard.preprocess.drain_config import make_drain_miner
from log_guard.session import PROJECT_ROOT

_RAW_DIR = PROJECT_ROOT / "data" / "eval_1" / "raw"
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{12,}\b")


@dataclass(frozen=True)
class DrainProfile:
    n_lines: int
    n_clusters: int
    top_templates: list[tuple[str, int]]
    profile_masks: list[MaskingInstruction]
    suggested_sim_th: float


def _load_raw_lines(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = strip_kaggle_header(raw)
    cleaned = clean_log_content(raw)
    return [ln for ln in cleaned.splitlines() if ln.strip()]


def build_drain_profile(
  *,
    train_ids: list[int] | None = None,
    exp_cfg: dict | None = None,
) -> DrainProfile:
    """Pre-mine Drain on logs 1-9; suggest masks from high-cardinality tokens."""
    cfg = exp_cfg or {}
    ids = train_ids or list(range(1, 10))
    all_lines: list[str] = []
    for i in ids:
        path = _RAW_DIR / f"{i}.txt"
        if path.exists():
            all_lines.extend(_load_raw_lines(path))
    logger.info("Drain profile: {} lines from logs {}", len(all_lines), ids)

    miner, clusters = mine_drain(all_lines, cfg)
    rows = sorted(
        ((info["template"], info["count"]) for info in clusters.values()),
        key=lambda x: -x[1],
    )
    hex_hits = sum(1 for ln in all_lines if _HEX_TOKEN.search(ln))
    masks = list(cfg.get("profile_masks") or [])
    if hex_hits > 10:
        masks.append(MaskingInstruction(r"\b[0-9a-fA-F]{12,}\b", "HEX_LONG"))

    return DrainProfile(
        n_lines=len(all_lines),
        n_clusters=len(clusters),
        top_templates=rows[:30],
        profile_masks=masks,
        suggested_sim_th=cfg.get("drain_sim_th", 0.4),
    )


def train_miner_on_logs(
    miner,
    *,
    train_ids: list[int] | None = None,
) -> int:
    """Feed training logs into an existing miner; return line count."""
    ids = train_ids or list(range(1, 10))
    n = 0
    for i in ids:
        path = _RAW_DIR / f"{i}.txt"
        if not path.exists():
            continue
        for line in _load_raw_lines(path):
            miner.add_log_message(line)
            n += 1
    logger.info("Pre-warmed Drain miner on {} lines from {}", n, ids)
    return n


def create_trained_miner(exp_cfg: dict, train_ids: list[int] | None = None):
    profile = build_drain_profile(train_ids=train_ids, exp_cfg=exp_cfg)
    miner = make_drain_miner(
        sim_th=profile.suggested_sim_th,
        extra_delimiters=exp_cfg.get("drain_extra_delimiters"),
        extended_masks=exp_cfg.get("drain_extended_masks", False),
        drain_depth=exp_cfg.get("drain_depth"),
        profile_masks=profile.profile_masks,
    )
    train_miner_on_logs(miner, train_ids=train_ids)
    return miner, profile
