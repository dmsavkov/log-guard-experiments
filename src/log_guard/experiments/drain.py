import json
from collections import defaultdict

import pandas as pd
from loguru import logger

from log_guard.experiments.common import _build_config, _distill_and_judge, load_lines
from log_guard.log_prep import extract_error_lines
from log_guard.preprocess.drain_config import make_drain_miner
from log_guard.session import ExperimentSession


def mine_drain(lines: list[str], exp_cfg: dict | None = None) -> tuple[object, dict[int, dict]]:
    cfg = exp_cfg or {}
    miner = make_drain_miner(
        sim_th=cfg.get("drain_sim_th", 0.4),
        extra_delimiters=cfg.get("drain_extra_delimiters"),
        extended_masks=cfg.get("drain_extended_masks", False),
    )
    clusters: dict[int, dict] = defaultdict(lambda: {"template": "", "count": 0, "samples": []})

    for line in lines:
        if not line.strip():
            continue
        result = miner.add_log_message(line)
        cid = result["cluster_id"]
        entry = clusters[cid]
        entry["template"] = result["template_mined"]
        entry["count"] += 1
        if len(entry["samples"]) < 3:
            entry["samples"].append(line)

    return miner, dict(clusters)


def save_drain_artifacts(session: ExperimentSession, clusters: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for cid, info in sorted(clusters.items(), key=lambda x: -x[1]["count"]):
        rows.append(
            {
                "cluster_id": cid,
                "template": info["template"],
                "count": info["count"],
                "sample_lines": " ||| ".join(info["samples"]),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(session.intermediate_dir / "drain_templates.csv", index=False)

    summary = {
        "n_clusters": len(clusters),
        "total_lines": sum(c["count"] for c in clusters.values()),
        "top_20": rows[:20],
    }
    session.save_intermediate("drain_summary.json", json.dumps(summary, indent=2))
    session.record_phase("drain", summary)
    return df


def build_drain_payload(
    lines: list[str],
    clusters: dict[int, dict],
    *,
    top_n: int,
    manifest_lines: int = 0,
) -> str:
    parts: list[str] = []
    if manifest_lines > 0:
        parts.extend(["## Manifest (first lines)", *lines[:manifest_lines], ""])

    # Prefer low-frequency clusters with priority keywords (eval signal over tqdm noise).
    priority_kw = ("pass_rate", "code05e", "repair", "parallel", "predictions", "syntax")
    scored = []
    for cid, info in clusters.items():
        text = info["template"] + " " + " ".join(info["samples"])
        priority = any(k in text.lower() for k in priority_kw)
        scored.append((priority, -info["count"], cid, info))
    scored.sort(key=lambda x: (-int(x[0]), x[1]))

    parts.append(f"## Drain Templates (priority-first, up to {top_n})")
    for _, _, cid, info in scored[:top_n]:
        parts.append(f"### Cluster {cid} (count={info['count']})")
        parts.append(f"Template: {info['template']}")
        for sample in info["samples"][:2]:
            parts.append(f"  Sample: {sample}")
        parts.append("")

    errors = extract_error_lines(lines)
    if errors:
        parts.append("## Error / Metric Lines")
        parts.extend(errors)

    return "\n".join(parts)


def run_drain_pipeline(
    exp_id: str,
    exp_cfg: dict,
    lines: list[str],
    *,
    preliminary: bool,
    dry_run: bool,
) -> ExperimentSession:
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))
    _, clusters = mine_drain(lines, exp_cfg)
    save_drain_artifacts(session, clusters)
    payload = build_drain_payload(
        lines,
        clusters,
        top_n=exp_cfg["drain_top_n"],
        manifest_lines=exp_cfg.get("manifest_lines", 0),
    )
    logger.info("{} payload: {} chars from {} clusters", exp_id, len(payload), len(clusters))
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session


def run_drain(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    lines, _ = load_lines(preliminary)
    return run_drain_pipeline("drain", exp_cfg, lines, preliminary=preliminary, dry_run=dry_run)
