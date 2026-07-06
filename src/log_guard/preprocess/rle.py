"""Drain RLE state-machine compression (LogPare-style)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from log_guard.log_filter import is_priority_line
from log_guard.preprocess.drain_config import make_drain_miner
from log_guard.preprocess.vocab import rle_block

_NUMERIC = re.compile(r"\b\d+\.?\d*\b")


@dataclass
class _RunState:
    cluster_id: int
    template: str
    count: int = 0
    first_line: str = ""
    last_line: str = ""


@dataclass(frozen=True)
class RleStats:
    input_lines: int
    output_lines: int
    rle_blocks: int
    priority_passthrough: int


def _param_summary(line: str) -> str:
    nums = _NUMERIC.findall(line)
    return nums[0] if nums else line.strip()[:80]


def encode_rle(
    lines: list[str],
    *,
    exp_cfg: dict,
    pre_warmed_miner=None,
    sample_lines: int = 0,
) -> tuple[list[str], RleStats, object]:
    """Stream lines through Drain; emit RLE blocks on template transitions."""
    miner = pre_warmed_miner or make_drain_miner(
        sim_th=exp_cfg.get("drain_sim_th", 0.4),
        extra_delimiters=exp_cfg.get("drain_extra_delimiters"),
        extended_masks=exp_cfg.get("drain_extended_masks", False),
        drain_depth=exp_cfg.get("drain_depth"),
        profile_masks=exp_cfg.get("profile_masks"),
    )

    out: list[str] = []
    state: _RunState | None = None
    rle_blocks = 0
    priority_passthrough = 0

    def flush() -> None:
        nonlocal state, rle_blocks
        if state is None or state.count == 0:
            return
        if state.count == 1:
            out.append(state.first_line)
        else:
            first = _param_summary(state.first_line)
            last = _param_summary(state.last_line)
            if sample_lines > 0:
                out.append(
                    rle_block(
                        cluster_id=state.cluster_id,
                        count=state.count,
                        template=state.template,
                        first=first,
                        last=last,
                    )
                )
            else:
                out.append(
                    rle_block(
                        cluster_id=state.cluster_id,
                        count=state.count,
                        template=state.template,
                        first=first,
                        last=last,
                    )
                )
            rle_blocks += 1
        state = None

    for line in lines:
        if not line.strip():
            continue
        if is_priority_line(line):
            flush()
            out.append(line)
            priority_passthrough += 1
            continue

        result = miner.add_log_message(line)
        cid = result["cluster_id"]
        template = result["template_mined"]

        if state is None:
            state = _RunState(cluster_id=cid, template=template, count=1, first_line=line, last_line=line)
        elif state.cluster_id == cid:
            state.count += 1
            state.last_line = line
        else:
            flush()
            state = _RunState(cluster_id=cid, template=template, count=1, first_line=line, last_line=line)

    flush()
    stats = RleStats(
        input_lines=len(lines),
        output_lines=len(out),
        rle_blocks=rle_blocks,
        priority_passthrough=priority_passthrough,
    )
    return out, stats, miner
