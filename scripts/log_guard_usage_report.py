#!/usr/bin/env python3
"""LogGuard usage inspection report.

=============================================================================
PURPOSE
=============================================================================
Build a comprehensive Markdown report of how ``lg`` is actually used, from
the on-disk corpus under LOGGUARD_HOME (default ``~/.logguard``):

  • telemetry.jsonl     — every lg subcommand invocation (run/read/raw/…)
  • <id>/meta.json      — per-run compression + routing metadata
  • <id>/phases.json    — per-stage pipeline metrics (full_pipe / read only)
  • <id>/raw.txt, lg, values.json, intermediate/  — artifact inventory

Default population = agent-facing traffic only (experimental runs excluded).
That matches ``lg stats`` / ``lg history`` filtering.

=============================================================================
MARKING YOUR OWN PROBES (DO NOT TELL THE AGENT)
=============================================================================
Probe / inspection / manual runs should be tagged so they do not pollute
agent-reality stats. Prefer one of:

  # Hidden CLI flag (omitted from --help)
  uv run lg run --experimental --dry-run echo hello
  uv run lg read --experimental path/to.log

  # Env var (also works for stats/history/raw/get/debug)
  set LOGGUARD_EXPERIMENTAL=1          # Windows cmd
  $env:LOGGUARD_EXPERIMENTAL = "1"     # PowerShell
  export LOGGUARD_EXPERIMENTAL=1        # bash

Tagged runs are still fully saved (same artifacts + telemetry). They only
change the default filter: ``experimental == true`` is excluded unless you
pass ``--include-experimental``.

Never document this flag in agent .cursorrules / README agent sections.

=============================================================================
HOW TO RUN
=============================================================================
From repo root:

  uv run python scripts/log_guard_usage_report.py

Common configurations:

  # Default: agent-only, all time, write MD + optional plots
  uv run python scripts/log_guard_usage_report.py

  # Include your tagged probe runs
  uv run python scripts/log_guard_usage_report.py --include-experimental

  # Time window (ISO date or full timestamp)
  uv run python scripts/log_guard_usage_report.py --since 2026-07-13 --until 2026-07-17

  # Focus on wrapped commands matching a regex
  uv run python scripts/log_guard_usage_report.py --cmd-regex "pytest|git"

  # Only lg run / lg read artifact work
  uv run python scripts/log_guard_usage_report.py --subcommand run --subcommand read

  # Track / exit / distill filters
  uv run python scripts/log_guard_usage_report.py --track full_pipe --exit nonzero
  uv run python scripts/log_guard_usage_report.py --distill only --min-raw-chars 1000

  # Alternate corpus / no plots
  uv run python scripts/log_guard_usage_report.py --home C:\\Users\\You\\.logguard --no-plots

Output always lands in::

  analysis/reports/log_guard_stats_<YYYYMMDD_HHMMSS>.md
  analysis/reports/log_guard_stats_<YYYYMMDD_HHMMSS>_plots/   (if plots enabled)

=============================================================================
HOW TO READ THE REPORT
=============================================================================
Sections are ordered for decision-making, not for schema dump order.

1. Corpus hygiene
   Do totals make sense? How many experimental vs production? Orphan
   telemetry vs missing metas? Pollution like ``lg run lg stats``?

2. Volume & fingerprints
   Which base tools are wrapped (pytest, git, uv, vim…)? Interactive /
   daemon hits should be rare if agent rules are followed.

3. Track / routing
   Mix of full_pipe vs rtk_* vs pytest_native vs passthrough vs daemon_warn.
   High full_pipe on tiny successful commands may mean misrouting.

4. Compression efficiency (core metric)
   **Reduction** = 1 − (compressed / raw). Goal often >80%% reduction.
   meta.json stores **retention** as compression_ratio (= compressed/raw).
   pytest_success rows compress almost to nothing — called out separately
   so they do not flatter averages.

5. LLM / distill
   distill_called rate, especially on exit 0 (possible waste) vs failures
   (expected). Latency conditioned on distill.

6. Exit codes & latency
   Failure mix; wall-clock latency (includes child process time).

7. Follow-ups (raw / get / debug)
   High raw-after-run rate ⇒ agent distrusts compression.

8. Phase funnel (when phases.json exists)
   Char deltas per stage; distill skipped vs called vs failed.

9. Artifact inventory
   Which runs have values / intermediates / distillation.md.

Tables use Markdown. Percentages are of the **filtered** population unless
a subsection says otherwise. Empty sections mean no matching rows.

=============================================================================
METRIC DEFINITIONS (SHORT)
=============================================================================
retention     compressed_chars / raw_chars          (meta compression_ratio)
reduction     1 − retention                         (chars removed fraction)
chars_saved   raw_chars − compressed_chars
latency_ms    wall clock for the whole lg invocation (telemetry only)
track         pre-pipeline router label
route         length route inside full_pipe (very_short/short/full/…)

=============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from log_guard.lg.classify import classify_base_command  # noqa: E402
from log_guard.lg.storage import list_run_metas, logguard_home, run_dir  # noqa: E402
from log_guard.lg.telemetry import read_telemetry  # noqa: E402

REPORT_DIR = _ROOT / "analysis" / "reports"
REDUCTION_GOAL = 0.80
ARTIFACT_SUBCOMMANDS = frozenset({"run", "read"})
META_SUBCOMMANDS = frozenset({"raw", "get", "stats", "history", "debug"})


# ---------------------------------------------------------------------------
# Parsing / filtering
# ---------------------------------------------------------------------------


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text = text + "T00:00:00+00:00"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SystemExit(f"Invalid timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _row_ts(row: dict[str, Any]) -> datetime | None:
    raw = row.get("timestamp")
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _in_window(row: dict[str, Any], since: datetime | None, until: datetime | None) -> bool:
    ts = _row_ts(row)
    if ts is None:
        return since is None and until is None
    if since is not None and ts < since:
        return False
    if until is not None and ts > until:
        return False
    return True


def _match_exit(exit_code: Any, mode: str | None) -> bool:
    if mode is None or mode == "all":
        return True
    if exit_code is None:
        return False
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        return False
    if mode == "0":
        return code == 0
    if mode == "nonzero":
        return code != 0
    try:
        return code == int(mode)
    except ValueError:
        return False


def _match_distill(row: dict[str, Any], mode: str) -> bool:
    if mode == "all":
        return True
    called = bool(row.get("distill_called"))
    if mode == "only":
        return called
    if mode == "never":
        return not called
    return True


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    include_experimental: bool,
    since: datetime | None,
    until: datetime | None,
    subcommands: set[str] | None,
    tracks: set[str] | None,
    cmd_regex: re.Pattern[str] | None,
    exit_mode: str | None,
    distill_mode: str,
    min_raw_chars: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if not include_experimental and row.get("experimental"):
            continue
        if not _in_window(row, since, until):
            continue
        sub = str(row.get("subcommand") or "")
        if subcommands is not None and sub not in subcommands:
            continue
        track = row.get("track")
        if tracks is not None and str(track or "") not in tracks:
            continue
        cmd = str(row.get("cmd") or "")
        if cmd_regex is not None and not cmd_regex.search(cmd):
            continue
        if not _match_exit(row.get("exit_code"), exit_mode):
            continue
        if not _match_distill(row, distill_mode):
            continue
        if int(row.get("raw_chars") or 0) < min_raw_chars:
            continue
        out.append(row)
    return out


def filter_metas(
    metas: list[dict[str, Any]],
    *,
    include_experimental: bool,
    since: datetime | None,
    until: datetime | None,
    tracks: set[str] | None,
    cmd_regex: re.Pattern[str] | None,
    exit_mode: str | None,
    distill_mode: str,
    min_raw_chars: int,
    subcommands: set[str] | None,
) -> list[dict[str, Any]]:
    """Metas are run/read artifacts only."""
    if subcommands is not None and not (subcommands & ARTIFACT_SUBCOMMANDS):
        return []
    out: list[dict[str, Any]] = []
    for m in metas:
        if not include_experimental and m.get("experimental"):
            continue
        if not _in_window(m, since, until):
            continue
        if tracks is not None and str(m.get("track") or "") not in tracks:
            continue
        cmd = str(m.get("cmd") or "")
        if cmd_regex is not None and not cmd_regex.search(cmd):
            continue
        if not _match_exit(m.get("exit_code"), exit_mode):
            continue
        if not _match_distill(m, distill_mode):
            continue
        if int(m.get("raw_chars") or 0) < min_raw_chars:
            continue
        if subcommands is not None:
            is_read = cmd.startswith("read ")
            if is_read and "read" not in subcommands:
                continue
            if not is_read and "run" not in subcommands:
                continue
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------


def _pct(n: int, d: int) -> str:
    if d <= 0:
        return "n/a"
    return f"{100.0 * n / d:.1f}%"


def _fmt_num(x: float | int) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return f"{int(x):,}"
    return f"{x:,.2f}"


def _safe_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    values = sorted(values)
    n = len(values)

    def pct(p: float) -> float:
        if n == 1:
            return values[0]
        idx = min(n - 1, max(0, int(math.ceil(p / 100.0 * n) - 1)))
        return values[idx]

    return {
        "n": float(n),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": pct(90),
        "p99": pct(99),
        "min": values[0],
        "max": values[-1],
    }


def _reduction(raw: int, compressed: int) -> float | None:
    if raw <= 0:
        return None
    return 1.0 - (compressed / raw)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No rows._\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _counter_table(counter: Counter[str], *, total: int | None = None, top: int = 30) -> str:
    rows: list[list[str]] = []
    for name, count in counter.most_common(top):
        cells = [name or "(empty)", str(count)]
        if total is not None:
            cells.append(_pct(count, total))
        rows.append(cells)
    headers = ["name", "count"] + (["share"] if total is not None else [])
    return _md_table(headers, rows)


def _load_phases(run_id: str) -> dict[str, Any] | None:
    path = run_dir(run_id) / "phases.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _artifact_flags(run_id: str) -> dict[str, bool]:
    base = run_dir(run_id)
    return {
        "raw.txt": (base / "raw.txt").is_file(),
        "lg": (base / "lg").is_file(),
        "meta.json": (base / "meta.json").is_file(),
        "values.json": (base / "values.json").is_file(),
        "phases.json": (base / "phases.json").is_file(),
        "intermediate/": (base / "intermediate").is_dir(),
        "distillation.md": (base / "intermediate" / "distillation.md").is_file(),
    }


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------


def build_report(
    *,
    telemetry: list[dict[str, Any]],
    metas: list[dict[str, Any]],
    all_telemetry: list[dict[str, Any]],
    all_metas: list[dict[str, Any]],
    filters_desc: list[str],
    join_phases: bool,
) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# LogGuard usage report",
        "",
        f"Generated: **{now}**",
        f"Home: `{logguard_home()}`",
        "",
        "## Filters applied",
        "",
    ]
    for item in filters_desc:
        lines.append(f"- {item}")
    lines.extend(["", "---", ""])

    # --- A. Corpus hygiene -------------------------------------------------
    exp_meta = sum(1 for m in all_metas if m.get("experimental"))
    exp_tel = sum(1 for t in all_telemetry if t.get("experimental"))
    tel_ids = {str(t.get("run_id")) for t in telemetry if t.get("run_id")}
    meta_ids = {str(m.get("id")) for m in metas if m.get("id")}
    orphan_tel = sorted(tel_ids - meta_ids - {"None"})
    orphan_meta = sorted(meta_ids - tel_ids)
    pollution = [
        m
        for m in metas
        if re.match(r"(?i)^lg(\s|$)", str(m.get("cmd") or "").strip())
    ]

    lines.extend(
        [
            "## 1. Corpus hygiene",
            "",
            _md_table(
                ["metric", "value"],
                [
                    ["All metas on disk", str(len(all_metas))],
                    ["All telemetry rows on disk", str(len(all_telemetry))],
                    ["Filtered metas (this report)", str(len(metas))],
                    ["Filtered telemetry (this report)", str(len(telemetry))],
                    ["Experimental metas (disk)", f"{exp_meta} ({_pct(exp_meta, len(all_metas))})"],
                    ["Experimental telemetry (disk)", f"{exp_tel} ({_pct(exp_tel, len(all_telemetry))})"],
                    ["Telemetry run_ids without meta (filtered)", str(len(orphan_tel))],
                    ["Metas without telemetry run_id (filtered)", str(len(orphan_meta))],
                    ["Pollution: cmd starts with `lg `", str(len(pollution))],
                ],
            ),
            "",
        ]
    )
    if pollution:
        lines.append("Pollution samples (wrap `lg` inside `lg run` — usually accidental):")
        lines.append("")
        lines.append(
            _md_table(
                ["id", "cmd", "raw→comp"],
                [
                    [
                        str(m.get("id")),
                        str(m.get("cmd"))[:60],
                        f"{m.get('raw_chars')}→{m.get('compressed_chars')}",
                    ]
                    for m in pollution[:15]
                ],
            )
        )
        lines.append("")

    # --- B. Volume & fingerprints ------------------------------------------
    sub_counts = Counter(str(t.get("subcommand") or "?") for t in telemetry)
    artifact_tel = [t for t in telemetry if t.get("subcommand") in ARTIFACT_SUBCOMMANDS]
    base_counts: Counter[str] = Counter()
    for m in metas:
        cmd = str(m.get("cmd") or "")
        if cmd.startswith("read "):
            base_counts["(lg read)"] += 1
        else:
            base_counts[classify_base_command(cmd)] += 1
    top_cmds = Counter(str(m.get("cmd") or "(empty)")[:80] for m in metas)

    lines.extend(
        [
            "## 2. Volume & command fingerprinting",
            "",
            "### Telemetry subcommands",
            "",
            _counter_table(sub_counts, total=len(telemetry)),
            "",
            "### Base executables (from meta `cmd`)",
            "",
            _counter_table(base_counts, total=len(metas)),
            "",
            "### Top full commands (truncated)",
            "",
            _counter_table(top_cmds, total=len(metas), top=25),
            "",
        ]
    )

    # --- C. Tracks ---------------------------------------------------------
    track_counts = Counter(str(m.get("track") or "unknown") for m in metas)
    rtk_true = sum(1 for m in metas if m.get("rtk_used") is True)
    rtk_false = sum(1 for m in metas if m.get("rtk_used") is False)
    shell_true = sum(1 for m in metas if m.get("shell_mode") is True)
    dry_true = sum(1 for m in metas if m.get("dry_run") is True)
    passthrough_n = sum(1 for m in metas if m.get("passthrough"))
    pytest_ok = sum(1 for m in metas if m.get("pytest_success"))
    route_counts = Counter(str(m.get("route")) for m in metas if m.get("route"))

    lines.extend(
        [
            "## 3. Routing / track distribution",
            "",
            _counter_table(track_counts, total=len(metas)),
            "",
            _md_table(
                ["flag", "count", "share of metas"],
                [
                    ["rtk_used=true", str(rtk_true), _pct(rtk_true, len(metas))],
                    ["rtk_used=false", str(rtk_false), _pct(rtk_false, len(metas))],
                    ["shell_mode=true", str(shell_true), _pct(shell_true, len(metas))],
                    ["dry_run=true", str(dry_true), _pct(dry_true, len(metas))],
                    ["passthrough=true", str(passthrough_n), _pct(passthrough_n, len(metas))],
                    ["pytest_success=true", str(pytest_ok), _pct(pytest_ok, len(metas))],
                ],
            ),
            "",
            "### Length route (`route` on full_pipe / read)",
            "",
            _counter_table(route_counts, total=sum(route_counts.values()) or 1) if route_counts else "_No route field._\n",
            "",
        ]
    )

    # --- D. Compression ----------------------------------------------------
    raw_sum = sum(int(m.get("raw_chars") or 0) for m in metas)
    comp_sum = sum(int(m.get("compressed_chars") or 0) for m in metas)
    saved_sum = max(0, raw_sum - comp_sum)
    retention = (comp_sum / raw_sum) if raw_sum else 1.0
    reduction = 1.0 - retention
    reductions: list[float] = []
    reductions_no_pytest: list[float] = []
    for m in metas:
        r = _reduction(int(m.get("raw_chars") or 0), int(m.get("compressed_chars") or 0))
        if r is None:
            continue
        reductions.append(r)
        if not m.get("pytest_success"):
            reductions_no_pytest.append(r)
    hit_goal = sum(1 for r in reductions if r >= REDUCTION_GOAL)
    hit_goal_np = sum(1 for r in reductions_no_pytest if r >= REDUCTION_GOAL)
    red_stats = _safe_stats(reductions)
    red_stats_np = _safe_stats(reductions_no_pytest)

    by_track_red: dict[str, list[float]] = defaultdict(list)
    for m in metas:
        r = _reduction(int(m.get("raw_chars") or 0), int(m.get("compressed_chars") or 0))
        if r is not None:
            by_track_red[str(m.get("track") or "unknown")].append(r)

    lines.extend(
        [
            "## 4. Deterministic compression efficiency",
            "",
            "> **retention** = compressed/raw (stored as `compression_ratio`).  ",
            f"> **reduction** = 1 − retention (goal often ≥ {REDUCTION_GOAL:.0%}).",
            "",
            _md_table(
                ["metric", "value"],
                [
                    ["Runs (metas)", str(len(metas))],
                    ["Total raw chars", _fmt_num(raw_sum)],
                    ["Total compressed chars", _fmt_num(comp_sum)],
                    ["Total chars saved", _fmt_num(saved_sum)],
                    ["Overall retention", f"{retention:.2%}"],
                    ["Overall reduction", f"{reduction:.2%}"],
                    ["Est. tokens saved (chars/4)", _fmt_num(saved_sum // 4)],
                    [
                        f"Runs with reduction ≥ {REDUCTION_GOAL:.0%}",
                        f"{hit_goal} / {len(reductions)} ({_pct(hit_goal, len(reductions))})",
                    ],
                    [
                        f"Same excl. pytest_success",
                        f"{hit_goal_np} / {len(reductions_no_pytest)} ({_pct(hit_goal_np, len(reductions_no_pytest))})",
                    ],
                ],
            ),
            "",
            "### Reduction distribution (per run)",
            "",
            _md_table(
                ["stat", "all metas", "excl. pytest_success"],
                [
                    ["n", _fmt_num(red_stats.get("n", 0)), _fmt_num(red_stats_np.get("n", 0))],
                    ["mean", f"{red_stats.get('mean', 0):.2%}", f"{red_stats_np.get('mean', 0):.2%}"],
                    ["median", f"{red_stats.get('median', 0):.2%}", f"{red_stats_np.get('median', 0):.2%}"],
                    ["p90", f"{red_stats.get('p90', 0):.2%}", f"{red_stats_np.get('p90', 0):.2%}"],
                    ["min", f"{red_stats.get('min', 0):.2%}", f"{red_stats_np.get('min', 0):.2%}"],
                    ["max", f"{red_stats.get('max', 0):.2%}", f"{red_stats_np.get('max', 0):.2%}"],
                ],
            )
            if red_stats
            else "_No reduction samples._\n",
            "",
            "### Mean reduction by track",
            "",
            _md_table(
                ["track", "n", "mean reduction", "median"],
                [
                    [
                        track,
                        str(len(vals)),
                        f"{statistics.fmean(vals):.2%}",
                        f"{statistics.median(vals):.2%}",
                    ]
                    for track, vals in sorted(by_track_red.items(), key=lambda kv: -len(kv[1]))
                ],
            )
            if by_track_red
            else "_No data._\n",
            "",
        ]
    )

    # --- E. Distill --------------------------------------------------------
    distill_n = sum(1 for m in metas if m.get("distill_called"))
    distill_ok = sum(1 for m in metas if m.get("distill_called") and int(m.get("exit_code") or 0) == 0)
    distill_fail = sum(1 for m in metas if m.get("distill_called") and int(m.get("exit_code") or 0) != 0)
    lines.extend(
        [
            "## 5. LLM engagement (distill)",
            "",
            _md_table(
                ["metric", "value"],
                [
                    ["distill_called=true", f"{distill_n} ({_pct(distill_n, len(metas))})"],
                    ["distill on exit 0 (possible waste)", f"{distill_ok} ({_pct(distill_ok, len(metas))})"],
                    ["distill on exit ≠ 0", f"{distill_fail} ({_pct(distill_fail, len(metas))})"],
                ],
            ),
            "",
        ]
    )
    distill_by_track = Counter(
        str(m.get("track") or "?") for m in metas if m.get("distill_called")
    )
    if distill_by_track:
        lines.extend(["### Distill calls by track", "", _counter_table(distill_by_track), ""])

    # --- F. Exit codes -----------------------------------------------------
    exit_counts = Counter()
    for m in metas:
        ec = m.get("exit_code")
        exit_counts[str(ec) if ec is not None else "null"] += 1
    success_n = sum(1 for m in metas if m.get("exit_code") == 0)
    lines.extend(
        [
            "## 6. Exit codes / reliability",
            "",
            _md_table(
                ["metric", "value"],
                [
                    ["exit_code == 0", f"{success_n} ({_pct(success_n, len(metas))})"],
                    ["exit_code != 0", f"{len(metas) - success_n} ({_pct(len(metas) - success_n, len(metas))})"],
                ],
            ),
            "",
            _counter_table(exit_counts, total=len(metas)),
            "",
        ]
    )

    # --- G. Latency (telemetry) --------------------------------------------
    lat_all = [float(t["latency_ms"]) for t in telemetry if t.get("latency_ms") is not None]
    lat_art = [
        float(t["latency_ms"])
        for t in artifact_tel
        if t.get("latency_ms") is not None
    ]
    lat_distill = [
        float(t["latency_ms"])
        for t in artifact_tel
        if t.get("latency_ms") is not None and t.get("distill_called")
    ]
    lat_nod = [
        float(t["latency_ms"])
        for t in artifact_tel
        if t.get("latency_ms") is not None and not t.get("distill_called")
    ]
    lat_stats = _safe_stats(lat_all)
    slowest = sorted(
        [t for t in artifact_tel if t.get("latency_ms") is not None],
        key=lambda t: float(t["latency_ms"]),
        reverse=True,
    )[:15]

    lines.extend(
        [
            "## 7. Performance & latency",
            "",
            "> `latency_ms` is wall-clock for the whole `lg` invocation (includes child process).",
            "",
            _md_table(
                ["population", "n", "mean ms", "median", "p90", "max"],
                [
                    [
                        "all telemetry",
                        _fmt_num(lat_stats.get("n", 0)),
                        _fmt_num(lat_stats.get("mean", 0)),
                        _fmt_num(lat_stats.get("median", 0)),
                        _fmt_num(lat_stats.get("p90", 0)),
                        _fmt_num(lat_stats.get("max", 0)),
                    ],
                    *[
                        [
                            label,
                            _fmt_num(s.get("n", 0)),
                            _fmt_num(s.get("mean", 0)),
                            _fmt_num(s.get("median", 0)),
                            _fmt_num(s.get("p90", 0)),
                            _fmt_num(s.get("max", 0)),
                        ]
                        for label, s in [
                            ("run+read", _safe_stats(lat_art)),
                            ("distill=true", _safe_stats(lat_distill)),
                            ("distill=false", _safe_stats(lat_nod)),
                        ]
                        if s
                    ],
                ],
            )
            if lat_stats
            else "_No latency samples._\n",
            "",
            "### Slowest artifact invocations",
            "",
            _md_table(
                ["run_id", "ms", "track", "distill", "raw", "cmd"],
                [
                    [
                        str(t.get("run_id")),
                        _fmt_num(float(t["latency_ms"])),
                        str(t.get("track") or ""),
                        str(bool(t.get("distill_called"))),
                        str(t.get("raw_chars") or 0),
                        str(t.get("cmd") or "")[:50],
                    ]
                    for t in slowest
                ],
            )
            if slowest
            else "_No rows._\n",
            "",
        ]
    )

    # --- H. Intervals & follow-ups -----------------------------------------
    run_tel = sorted(
        [t for t in telemetry if t.get("subcommand") == "run" and _row_ts(t)],
        key=lambda t: _row_ts(t) or datetime.min.replace(tzinfo=UTC),
    )
    intervals: list[float] = []
    for a, b in zip(run_tel, run_tel[1:]):
        ta, tb = _row_ts(a), _row_ts(b)
        if ta and tb:
            intervals.append((tb - ta).total_seconds())
    interval_stats = _safe_stats(intervals)

    follow_raw = Counter(str(t.get("run_id")) for t in telemetry if t.get("subcommand") == "raw" and t.get("run_id"))
    follow_get = Counter(str(t.get("run_id")) for t in telemetry if t.get("subcommand") == "get" and t.get("run_id"))
    follow_dbg = Counter(str(t.get("run_id")) for t in telemetry if t.get("subcommand") == "debug" and t.get("run_id"))
    artifact_ids = {str(m.get("id")) for m in metas}
    raw_after = sum(1 for rid in artifact_ids if follow_raw[rid] > 0)

    lines.extend(
        [
            "## 8. Cadence & follow-up behavior",
            "",
            _md_table(
                ["metric", "value"],
                [
                    ["`lg run` count (filtered telemetry)", str(len(run_tel))],
                    [
                        "Interval between consecutive runs (s) mean/median/p90",
                        (
                            f"{interval_stats.get('mean', 0):.1f} / "
                            f"{interval_stats.get('median', 0):.1f} / "
                            f"{interval_stats.get('p90', 0):.1f}"
                            if interval_stats
                            else "n/a"
                        ),
                    ],
                    ["Unique run_ids with ≥1 `lg raw`", str(len(follow_raw))],
                    ["Unique run_ids with ≥1 `lg get`", str(len(follow_get))],
                    ["Unique run_ids with ≥1 `lg debug`", str(len(follow_dbg))],
                    [
                        "Filtered metas later opened via `raw`",
                        f"{raw_after} ({_pct(raw_after, len(metas))})",
                    ],
                ],
            ),
            "",
            "### Meta-subcommand volume",
            "",
            _counter_table(
                Counter(str(t.get("subcommand")) for t in telemetry if t.get("subcommand") in META_SUBCOMMANDS),
                total=len(telemetry),
            ),
            "",
        ]
    )

    # --- I. Phases ---------------------------------------------------------
    if join_phases:
        stage_deltas: dict[str, list[float]] = defaultdict(list)
        distill_outcomes: Counter[str] = Counter()
        with_phases = 0
        for m in metas:
            rid = str(m.get("id") or "")
            phases_doc = _load_phases(rid)
            if not phases_doc:
                continue
            with_phases += 1
            phases = phases_doc.get("phases") or {}
            for name, payload in phases.items():
                if not isinstance(payload, dict):
                    continue
                before = payload.get("chars_before")
                after = payload.get("chars_after")
                if isinstance(before, (int, float)) and isinstance(after, (int, float)) and before > 0:
                    stage_deltas[name].append(1.0 - (after / before))
            d = phases.get("distill") or {}
            if isinstance(d, dict):
                if d.get("failed"):
                    distill_outcomes["failed"] += 1
                elif d.get("skipped"):
                    distill_outcomes[f"skipped:{d.get('reason', '?')}"] += 1
                elif d.get("model"):
                    distill_outcomes[f"called:{d.get('model')}"] += 1
                else:
                    distill_outcomes["other"] += 1

        lines.extend(
            [
                "## 9. Pipeline phase funnel (`phases.json`)",
                "",
                f"Metas with phases.json: **{with_phases}** / {len(metas)}",
                "",
                "### Mean stage reduction (chars_before → chars_after)",
                "",
                _md_table(
                    ["stage", "n", "mean reduction"],
                    [
                        [name, str(len(vals)), f"{statistics.fmean(vals):.2%}"]
                        for name, vals in sorted(stage_deltas.items())
                    ],
                )
                if stage_deltas
                else "_No stage char deltas._\n",
                "",
                "### Distill phase outcomes",
                "",
                _counter_table(distill_outcomes) if distill_outcomes else "_No distill phase rows._\n",
                "",
            ]
        )

    # --- J. Artifacts ------------------------------------------------------
    flag_counts: Counter[str] = Counter()
    for m in metas:
        rid = str(m.get("id") or "")
        for name, present in _artifact_flags(rid).items():
            if present:
                flag_counts[name] += 1
    lines.extend(
        [
            "## 10. Artifact inventory",
            "",
            _md_table(
                ["artifact", "metas present", "share"],
                [[name, str(flag_counts[name]), _pct(flag_counts[name], len(metas))] for name in sorted(flag_counts)],
            )
            if metas
            else "_No metas._\n",
            "",
            "---",
            "",
            "## Appendix: how to reproduce",
            "",
            "```bash",
            "uv run python scripts/log_guard_usage_report.py",
            "```",
            "",
            "Tag probe runs with `--experimental` or `LOGGUARD_EXPERIMENTAL=1` so they stay out of default stats.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def write_plots(
    plot_dir: Path,
    metas: list[dict[str, Any]],
    telemetry: list[dict[str, Any]],
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    plot_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    tracks = Counter(str(m.get("track") or "unknown") for m in metas)
    if tracks:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels, values = zip(*tracks.most_common())
        ax.bar(labels, values, color="#4c78a8")
        ax.set_title("Track distribution")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        path = plot_dir / "tracks.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)

    reductions = []
    for m in metas:
        r = _reduction(int(m.get("raw_chars") or 0), int(m.get("compressed_chars") or 0))
        if r is not None:
            reductions.append(r)
    if reductions:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(reductions, bins=20, color="#72b7b2", edgecolor="white")
        ax.axvline(REDUCTION_GOAL, color="#e45756", linestyle="--", label=f"goal {REDUCTION_GOAL:.0%}")
        ax.set_xlabel("reduction")
        ax.set_ylabel("runs")
        ax.set_title("Per-run reduction histogram")
        ax.legend()
        fig.tight_layout()
        path = plot_dir / "reduction_hist.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)

    points = [
        (int(t.get("raw_chars") or 0), float(t["latency_ms"]), bool(t.get("distill_called")))
        for t in telemetry
        if t.get("subcommand") in ARTIFACT_SUBCOMMANDS and t.get("latency_ms") is not None
    ]
    if points:
        fig, ax = plt.subplots(figsize=(7, 4))
        xs_d = [p[0] for p in points if p[2]]
        ys_d = [p[1] for p in points if p[2]]
        xs_n = [p[0] for p in points if not p[2]]
        ys_n = [p[1] for p in points if not p[2]]
        if xs_n:
            ax.scatter(xs_n, ys_n, alpha=0.6, label="no distill", color="#4c78a8")
        if xs_d:
            ax.scatter(xs_d, ys_d, alpha=0.7, label="distill", color="#e45756")
        ax.set_xlabel("raw_chars")
        ax.set_ylabel("latency_ms")
        ax.set_title("Latency vs raw size")
        ax.legend()
        fig.tight_layout()
        path = plot_dir / "latency_vs_raw.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a comprehensive LogGuard usage report from ~/.logguard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See module docstring for configuration guide and how to read the report.",
    )
    parser.add_argument(
        "--include-experimental",
        action="store_true",
        help="Include runs/telemetry tagged experimental (default: exclude)",
    )
    parser.add_argument("--since", help="Include rows with timestamp >= this (YYYY-MM-DD or ISO)")
    parser.add_argument("--until", help="Include rows with timestamp <= this (YYYY-MM-DD or ISO)")
    parser.add_argument(
        "--subcommand",
        action="append",
        dest="subcommands",
        help="Filter telemetry subcommand (repeatable): run, read, raw, get, stats, history, debug",
    )
    parser.add_argument(
        "--track",
        action="append",
        dest="tracks",
        help="Filter track (repeatable): full_pipe, rtk_lossless, …",
    )
    parser.add_argument("--cmd-regex", help="Regex matched against meta/telemetry cmd")
    parser.add_argument(
        "--exit",
        dest="exit_mode",
        default="all",
        help="Exit filter: all | 0 | nonzero | <code>",
    )
    parser.add_argument(
        "--distill",
        choices=("all", "only", "never"),
        default="all",
        help="Filter distill_called",
    )
    parser.add_argument("--min-raw-chars", type=int, default=0, help="Minimum raw_chars")
    parser.add_argument("--home", help="Override LOGGUARD_HOME for this process")
    parser.add_argument("--no-plots", action="store_true", help="Skip matplotlib plots")
    parser.add_argument(
        "--no-phases",
        action="store_true",
        help="Skip joining phases.json (faster on huge corpora)",
    )
    args = parser.parse_args(argv)

    if args.home:
        import os

        os.environ["LOGGUARD_HOME"] = args.home

    since = _parse_ts(args.since)
    until = _parse_ts(args.until)
    if until is not None and args.until and re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.until.strip()):
        # Inclusive end-of-day for date-only until
        until = until.replace(hour=23, minute=59, second=59)
    cmd_re = re.compile(args.cmd_regex) if args.cmd_regex else None
    subcommands = set(args.subcommands) if args.subcommands else None
    tracks = set(args.tracks) if args.tracks else None

    all_telemetry = read_telemetry()
    all_metas = list_run_metas()

    telemetry = filter_rows(
        all_telemetry,
        include_experimental=args.include_experimental,
        since=since,
        until=until,
        subcommands=subcommands,
        tracks=tracks,
        cmd_regex=cmd_re,
        exit_mode=None if args.exit_mode == "all" else args.exit_mode,
        distill_mode=args.distill,
        min_raw_chars=args.min_raw_chars,
    )
    metas = filter_metas(
        all_metas,
        include_experimental=args.include_experimental,
        since=since,
        until=until,
        tracks=tracks,
        cmd_regex=cmd_re,
        exit_mode=None if args.exit_mode == "all" else args.exit_mode,
        distill_mode=args.distill,
        min_raw_chars=args.min_raw_chars,
        subcommands=subcommands,
    )

    filters_desc = [
        f"include_experimental={args.include_experimental}",
        f"since={args.since or '—'}",
        f"until={args.until or '—'}",
        f"subcommand={sorted(subcommands) if subcommands else 'all'}",
        f"track={sorted(tracks) if tracks else 'all'}",
        f"cmd_regex={args.cmd_regex or '—'}",
        f"exit={args.exit_mode}",
        f"distill={args.distill}",
        f"min_raw_chars={args.min_raw_chars}",
        f"join_phases={not args.no_phases}",
    ]

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_md = REPORT_DIR / f"log_guard_stats_{stamp}.md"
    plot_dir = REPORT_DIR / f"log_guard_stats_{stamp}_plots"

    body = build_report(
        telemetry=telemetry,
        metas=metas,
        all_telemetry=all_telemetry,
        all_metas=all_metas,
        filters_desc=filters_desc,
        join_phases=not args.no_phases,
    )

    if not args.no_plots:
        plot_files = write_plots(plot_dir, metas, telemetry)
        if plot_files:
            plot_section = [
                "",
                "## Plots",
                "",
                *[f"![{name}]({plot_dir.name}/{name})" for name in plot_files],
                "",
            ]
            # Insert plots before appendix
            marker = "## Appendix: how to reproduce"
            if marker in body:
                body = body.replace(marker, "\n".join(plot_section) + marker)
            else:
                body += "\n" + "\n".join(plot_section)

    out_md.write_text(body, encoding="utf-8")
    print(f"Wrote {out_md}")
    if not args.no_plots and plot_dir.is_dir():
        print(f"Plots {plot_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
