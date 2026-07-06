"""Bundle run artifacts into a single markdown report for LLM analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow `python analysis/collect_llm_report.py` without `-m` or uv.
if __name__ == "__main__" and (pkg := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, pkg)

from loguru import logger

from analysis._lib.artifacts import DEFAULT_RESULTS_ROOT, load_run, resolve_run_path
from analysis._lib.flatten import config_variance_keys, flatten_json
from analysis._lib.metrics import judge_feedback_by_criterion, leaderboard_row
from analysis._lib.paths import PROJECT_ROOT, REPORTS_DIR
from analysis._lib.project_config import JUDGE_CRITERIA, REPORT_METRIC_KEYS, SCORE_HIGHLIGHT_THRESHOLD

DEFAULT_REPORTS_DIR = REPORTS_DIR

METRIC_KEYS = REPORT_METRIC_KEYS


def _run_label(run) -> str:
    return f"{run.topic}/{run.experiment}/{run.run_dir.name}"


def _json_block(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(":---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def section_executive_metrics(runs_loaded: list) -> str:
    lines = ["## 1. Executive Metrics Summary", ""]
    labels = [_run_label(r) for r in runs_loaded]
    summaries = [
        leaderboard_row(
            topic=r.topic,
            experiment=r.experiment,
            run_timestamp=r.run_timestamp,
            run_dir=r.rel_path,
            run_dir_path=r.run_dir,
            config=r.config,
            metrics=r.metrics,
        )
        for r in runs_loaded
    ]
    metric_names = [k for k in METRIC_KEYS if any(s.get(k) is not None for s in summaries)]
    table_rows = []
    for metric in metric_names:
        cells = []
        for s in summaries:
            val = s.get(metric)
            if metric == "score_above_threshold" and val is not None:
                cells.append("**yes**" if val else "no")
            elif metric == "judge_overall_score" and val is not None:
                mark = "**" if int(val) > SCORE_HIGHLIGHT_THRESHOLD else ""
                cells.append(f"{mark}{val}{mark}")
            else:
                cells.append(str(val) if val is not None else "—")
        table_rows.append([metric] + cells)
    lines.append(_markdown_table(["Metric", *labels], table_rows))
    lines.append("")
    lines.append(
        f"_Scores **bold** when `judge_overall_score` > {SCORE_HIGHLIGHT_THRESHOLD}. "
        f"Criteria are 0–3 each; overall max 15._"
    )
    return "\n".join(lines)


def section_judge_feedback(runs_loaded: list) -> str:
    lines = ["", "## 2. Judge Criteria Feedback", ""]
    for run in runs_loaded:
        judge = (run.metrics.get("phases") or {}).get("judge") or {}
        if not isinstance(judge, dict):
            lines.append(f"### {_run_label(run)}")
            lines.append("_No judge phase_")
            continue
        lines.append(f"### {_run_label(run)}")
        overall = judge.get("overall_score")
        verdict = judge.get("verdict", "—")
        summary = judge.get("verdict_summary", "")
        highlight = " **[PASSING TIER]**" if overall is not None and int(overall) > SCORE_HIGHLIGHT_THRESHOLD else ""
        lines.append(f"**Overall:** {overall}/15 — {verdict}{highlight}")
        if summary:
            lines.append(f"> {summary}")
        lines.append("")
        feedback = judge_feedback_by_criterion(judge)
        fb_rows = []
        for name in JUDGE_CRITERIA:
            entry = feedback.get(name, {})
            score = entry.get("score", "—")
            fb = (entry.get("feedback") or "").replace("|", "\\|").replace("\n", " ")
            fb_rows.append([name, str(score), fb[:500]])
        lines.append(_markdown_table(["Criterion", "Score", "Feedback"], fb_rows))
        lines.append("")
    return "\n".join(lines)


def section_config_variances(runs_loaded: list) -> str:
    lines = ["", "## 3. Configuration Variances", ""]
    configs = [r.config for r in runs_loaded]
    labels = [_run_label(r) for r in runs_loaded]
    variance_keys = config_variance_keys(configs)
    flats = [flatten_json(c) for c in configs]
    if not variance_keys:
        lines.append("_No config differences detected (semantic equality)._")
    else:
        table_rows = []
        for key in variance_keys:
            table_rows.append([key] + [str(f.get(key, "—")) for f in flats])
        lines.append(_markdown_table(["Parameter Path", *labels], table_rows))
    lines.append("")
    lines.append("### Manifests")
    for run, label in zip(runs_loaded, labels, strict=True):
        lines.append(f"#### {label}")
        if run.manifest:
            lines.append("```json")
            lines.append(_json_block(run.manifest))
            lines.append("```")
        else:
            lines.append("_manifest.json not found_")
    return "\n".join(lines)


def section_distillation_excerpts(runs_loaded: list, *, max_chars: int = 4000) -> str:
    lines = ["", "## 4. Distillation Outputs", ""]
    for run in runs_loaded:
        path = run.path_for("distillation.md")
        lines.append(f"### {_run_label(run)}")
        if not path.is_file():
            lines.append("_distillation.md not found_")
            continue
        text = path.read_text(encoding="utf-8")
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n... [truncated at {max_chars} chars; see results/{_run_label(run)}/distillation.md]"
        lines.append("```markdown")
        lines.append(text)
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def section_baseline_comparison(
    runs_loaded: list,
    *,
    baseline_rel: str,
    results_root: Path,
) -> str:
    lines = ["", "## 5. Baseline Comparison", ""]
    baseline_dir = resolve_run_path(baseline_rel, results_root=results_root)
    baseline_run = load_run(baseline_dir, results_root)
    if baseline_run is None:
        lines.append(f"_Baseline run not found: {baseline_rel}_")
        return "\n".join(lines)

    base_judge = (baseline_run.metrics.get("phases") or {}).get("judge") or {}
    base_overall = base_judge.get("overall_score")
    base_label = _run_label(baseline_run)
    lines.append(f"Baseline: **{base_label}** (overall={base_overall}/15)")
    lines.append("")

    for run in runs_loaded:
        if run.rel_path == baseline_run.rel_path:
            continue
        judge = (run.metrics.get("phases") or {}).get("judge") or {}
        cur_overall = judge.get("overall_score")
        delta = None
        if base_overall is not None and cur_overall is not None:
            delta = int(cur_overall) - int(base_overall)
        label = _run_label(run)
        lines.append(f"### {label} vs baseline")
        lines.append(f"- Overall: {cur_overall}/15 (Δ {delta:+d})" if delta is not None else f"- Overall: {cur_overall}/15")
        lines.append(f"- Verdict: {judge.get('verdict', '—')}")
        base_fb = judge_feedback_by_criterion(base_judge)
        cur_fb = judge_feedback_by_criterion(judge)
        for name in JUDGE_CRITERIA:
            bs = base_fb.get(name, {}).get("score")
            cs = cur_fb.get(name, {}).get("score")
            if bs != cs:
                lines.append(f"- **{name}:** {bs} → {cs}")
                cur_text = (cur_fb.get(name, {}).get("feedback") or "")[:300]
                if cur_text:
                    lines.append(f"  - Current feedback: {cur_text}")
        lines.append("")

    return "\n".join(lines)


def build_report(
    rel_paths: list[str],
    *,
    results_root: Path,
    baseline_rel: str | None,
    distillation_max_chars: int = 4000,
) -> str:
    runs_loaded = []
    for rel in rel_paths:
        run_dir = resolve_run_path(rel, results_root=results_root)
        run = load_run(run_dir, results_root)
        if run is None:
            logger.warning("Skipping missing run: {}", rel)
            continue
        phases = run.metrics.get("phases")
        if not isinstance(phases, dict) or "judge" not in phases:
            logger.warning("Skipping incomplete run (no judge): {}", rel)
            continue
        runs_loaded.append(run)

    if not runs_loaded:
        raise ValueError("No valid runs to report")

    commit = _git_commit_hash()
    parts = [
        "# LogGuard Error Analysis Report",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        f"_Git: {commit or 'unknown'}_",
        f"_Runs: {len(runs_loaded)}_",
        "",
        section_executive_metrics(runs_loaded),
        section_judge_feedback(runs_loaded),
        section_config_variances(runs_loaded),
        section_distillation_excerpts(runs_loaded, max_chars=distillation_max_chars),
    ]
    if baseline_rel:
        parts.append(section_baseline_comparison(runs_loaded, baseline_rel=baseline_rel, results_root=results_root))
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect LogGuard run artifacts into an LLM analysis report.",
        epilog=(
            "Examples (PowerShell — use backtick ` for line break, or one line):\n"
            "  python analysis/collect_llm_report.py results/v0.2/baseline_filtered/20260628T210529Z\n"
            "  python -m analysis.collect_llm_report results/v0.2/baseline_filtered/20260628T210529Z\n"
            "  log-guard-report results/v0.2/baseline_filtered/20260628T210529Z"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", nargs="+", help="Run paths relative to results/ (topic/exp/timestamp)")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline run path for score comparison section",
    )
    parser.add_argument("--output", "--out", dest="out", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Default reports directory")
    parser.add_argument("--distillation-max-chars", type=int, default=4000)
    args = parser.parse_args()

    out = args.out
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = args.output_dir / f"report_{ts}.md"

    report = build_report(
        args.runs,
        results_root=args.results_root,
        baseline_rel=args.baseline,
        distillation_max_chars=args.distillation_max_chars,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    logger.info("Wrote report ({} chars) to {}", len(report), out)


if __name__ == "__main__":
    main()
