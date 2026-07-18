"""Assess TB core runs: mechanical / setup / compression / pass schema.

Writes JSON under analysis/exploratory/data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python analysis/exploratory/assess_core_runs.py` without install.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis._lib.tb_run_audit import (  # noqa: E402
    apple_to_apple,
    summarize_run,
    write_json,
)

# Historical reference that passed 6/24 with gemma.
REF_BASELINE = ("baseline_gemini", "20260708T162154Z")
NEW_BASELINE = ("baseline_gemini", "20260717T184857Z")
NEW_ACTIVE = ("v23_active_cli_baseline_v3", "20260717T215400Z")
OLD_ACTIVE = ("v23_active_cli_baseline_v3", "20260717T134521Z")

BASELINE_PASS_TASKS = [
    "build-pmars",
    "cobol-modernization",
    "log-summary-date-ranges",
    "modernize-scientific-stack",
    "nginx-request-logging",
    "regex-log",
]


def _print_summary(label: str, s: dict) -> None:
    print(f"\n======== {label} ========")
    print(
        f"model={s['model']} parser={s['parser_model']} "
        f"mode_cfg={s['compression_mode_config']} mode_m={s['compression_mode_metrics']}"
    )
    print(
        f"passed={s['tasks_passed']}/{s['tasks_total']} cap={s['max_iterations']} "
        f"bash={s['bash_steps']} lg={s['lg_invocations']} lg_rate={s['lg_invocation_rate']}"
    )
    print("outcomes", s["outcomes"])
    print("step_buckets", s["step_buckets"])
    print("phases", s["phases"])
    print("harbor", s["harbor_job"])
    print("exception_counts", s["exception_counts"])
    print("setup_counts", s["setup_counts"])
    if s["mechanical_failures"]:
        print("mechanical:")
        for m in s["mechanical_failures"]:
            print(
                f"  {m['trial'][:40]} {m['exception_type']} | "
                f"{(m['exception_message'] or '')[:160].replace(chr(10), ' ')}"
            )
    if s["setup_failures"]:
        print("setup:")
        for m in s["setup_failures"]:
            print(
                f"  [{m['setup_class']}] {m['trial'][:40]} | "
                f"{(m['exception_message'] or '')[:180].replace(chr(10), ' ')}"
            )
    print("passes", [p["task"] for p in s["passes"]])


def main() -> None:
    ref = summarize_run(*REF_BASELINE)
    base = summarize_run(*NEW_BASELINE)
    active = summarize_run(*NEW_ACTIVE)
    old_active = summarize_run(*OLD_ACTIVE)

    aa = apple_to_apple(ref, base, tasks=BASELINE_PASS_TASKS)
    aa_active = apple_to_apple(ref, active, tasks=BASELINE_PASS_TASKS)

    # Passthrough / route stats from trajectories for active
    route_stats = _route_stats(NEW_ACTIVE)

    payload = {
        "ref_baseline_6pass": ref,
        "new_baseline_0pass": base,
        "new_active_flashlite": active,
        "old_active_gemma": old_active,
        "apple_to_apple_baseline_ref_vs_new": aa,
        "apple_to_apple_baseline_ref_vs_active": aa_active,
        "active_route_stats": route_stats,
        "python_pkg_analysis": _python_pkg_analysis(active, old_active),
        "why_baseline_regressed": _why_baseline_regressed(ref, base),
    }
    out = write_json("assess_20260717_baseline_and_active.json", payload)
    _print_summary("REF baseline gemma 6/24", ref)
    _print_summary("NEW baseline gemma 0/24", base)
    _print_summary("NEW active flash-lite 0/24", active)
    print("\nAPPLE-TO-APPLE (ref pass tasks → new baseline):")
    for row in aa:
        print(row["task"])
        print("  ref ", {k: row["left"].get(k) for k in ("steps", "passed", "ratio", "raw")})
        print("  new ", {k: row["right"].get(k) for k in ("steps", "passed", "ratio", "raw")})
    print("\nROUTE STATS (active new):", route_stats)
    print("\nPYTHON PKG:", payload["python_pkg_analysis"])
    print("\nWHY BASELINE:", payload["why_baseline_regressed"])
    print("\nwrote", out)


def _route_stats(arch_stamp: tuple[str, str]) -> dict:
    from collections import Counter
    import json
    from analysis._lib.tb_run_audit import core_run_dir, load_run

    data = load_run(core_run_dir(*arch_stamp))
    routes: Counter[str] = Counter()
    lg_true = lg_false = 0
    passthroughish = 0
    n_steps = 0
    for t in data["metrics"]["terminal_bench"]["per_task"]:
        rel = t.get("trajectory_path")
        if not rel:
            continue
        path = data["dir"] / rel
        if not path.exists():
            continue
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            n_steps += 1
            route = obj.get("compression_route") or "unknown"
            routes[route] += 1
            if obj.get("lg_invoked"):
                lg_true += 1
            else:
                lg_false += 1
            if route in {"passthrough", "active-cli-raw", "fallback"} or (
                obj.get("raw_chars") and obj.get("compressed_chars") == obj.get("raw_chars")
            ):
                passthroughish += 1
    return {
        "n_steps": n_steps,
        "routes": dict(routes),
        "lg_true": lg_true,
        "lg_false": lg_false,
        "passthroughish_steps": passthroughish,
        "passthroughish_frac": round(passthroughish / n_steps, 4) if n_steps else None,
    }


def _python_pkg_analysis(active: dict, old_active: dict) -> dict:
    def pack(s: dict) -> dict:
        by_class = s["setup_counts"]
        examples = [
            {
                "trial": x["trial"],
                "class": x["setup_class"],
                "msg": (x["exception_message"] or "")[:240],
            }
            for x in s["setup_failures"]
        ]
        return {
            "stamp": s["stamp"],
            "model": s["model"],
            "setup_counts": by_class,
            "n_setup": len(s["setup_failures"]),
            "n_mechanical": len(s["mechanical_failures"]),
            "n_exceptions": sum(v for k, v in s["exception_counts"].items() if k != "no_exception"),
            "examples": examples[:12],
        }

    return {
        "requires_python_release_pyproject": ">=3.12.1,<3.14 (releases/log-guard-v1.0.0/pyproject.toml)",
        "requires_python_cached_wheel_metadata": ">=3.13.5,<3.14 (dist/tb-active-cli/*.whl — STALE vs pyproject)",
        "new_active": pack(active),
        "old_active": pack(old_active),
        "note": (
            "Harbor install fails because the cached TB wheel METADATA requires "
            "Python>=3.13.5 while task images provide 3.11/3.12. Rebuild with "
            "build_release_wheel(force=True) after aligning Requires-Python."
        ),
    }


def _why_baseline_regressed(ref: dict, new: dict) -> dict:
    ref_pass = {p["task"] for p in ref["passes"]}
    new_null = {r["task"] for r in new["per_task"] if r["passed"] is None}
    new_false = {r["task"] for r in new["per_task"] if r["passed"] is False}
    return {
        "same_executor_model": ref["model"] == new["model"] == "gemma-4-31b-it",
        "ref_passes": sorted(ref_pass),
        "ref_pass_now_null": sorted(ref_pass & new_null),
        "ref_pass_now_false": sorted(ref_pass & new_false),
        "new_mechanical_n": len(new["mechanical_failures"]),
        "new_mechanical_types": sorted(
            {m["exception_type"] for m in new["mechanical_failures"] if m.get("exception_type")}
        ),
        "new_harbor_errors": (new.get("harbor_job") or {}).get("n_errored_trials"),
        "ref_harbor_nulls": ref["outcomes"].get("passed_null"),
        "compression_not_cause": {
            "new_ratio": new["phases"].get("compression_ratio"),
            "new_distill": new["phases"].get("distill_calls"),
            "note": "baseline arch keeps ratio 1.0 / distill 0 — no LG information loss on this board",
        },
        "primary_hypotheses": [
            "Free-tier / API mechanical failures (429, timeout, protocol) increased vs 20260708",
            "Gemma solution variance on scored tasks (passed=false with full trajectories)",
            "Longer max_iterations (30 vs 15) increases token burn under quota",
        ],
    }


if __name__ == "__main__":
    main()
