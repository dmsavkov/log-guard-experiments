"""CLI entrypoint for experiment runs."""

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loguru import logger

from experiments.registry import (
    ALL_EXPERIMENT_IDS,
    EXPERIMENTS,
    V01_EXPERIMENT_IDS,
    V02_EXPERIMENT_IDS,
    V03_EXPERIMENT_IDS,
    V04_EXPERIMENT_IDS,
    V05_EXPERIMENT_IDS,
    V06_EXPERIMENT_IDS,
    V07_EXPERIMENT_IDS,
    V08_EXPERIMENT_IDS,
    V09_EXPERIMENT_IDS,
    V10_EXPERIMENT_IDS,
    V11_EXPERIMENT_IDS,
    V12_EXPERIMENT_IDS,
    V13_EXPERIMENT_IDS,
    V13_PROBE_EVAL_IDS,
    V14_EXPERIMENT_IDS,
    V14_PROBE_EVAL_IDS,
    V15_EXPERIMENT_IDS,
    V15_PROBE_EVAL_IDS,
    V16_EXPERIMENT_IDS,
    V16_PROBE_EVAL_IDS,
    V17_EXPERIMENT_IDS,
    V17_PROBE_EVAL_IDS,
    V18_EXPERIMENT_IDS,
    V18_FAILED_PROBE_RERUN,
    V18_LINUX_KV_BUFFER_RERUN_IDS,
    V18_NEW_EXPERIMENT_PROBE_IDS,
    V18_NEW_OR_FIXED_IDS,
    V18_PROBE_EVAL_IDS,
    V19_CROSS_RUN_EXPERIMENT_IDS,
    V19_EXPERIMENT_IDS,
    V19_NEW_EXPERIMENT_IDS,
    V19_PROBE_EVAL_IDS,
    V20_EXPERIMENT_IDS,
    V20_NEW_EXPERIMENT_IDS,
    V20_PROBE_EVAL_IDS,
    V21_EXPERIMENT_IDS,
    V21_PROBE_EVAL_IDS,
    V21_STAGE0_IDS,
    V21_STAGE1_IDS,
    V21_STAGE2_IDS,
    V22_EXPERIMENT_IDS,
    V22_BASELINE_REEVAL_EVAL_IDS,
    V22_PROBE_EVAL_IDS,
    V22_SMOKE_EXPERIMENT_IDS,
    V22_FULL_PIPE_KV_RUNS,
    V23_EXPERIMENT_IDS,
    V23_SMOKE_RUNS,
    V23_VALIDATION_RUNS,
)
from log_guard.eval.suites import (
    HEADROOM_PROBE_EXPERIMENT_IDS,
    LOGHUB_MULTI_EVAL_EXPERIMENT_IDS,
    MULTI_EVAL_EXPERIMENT_IDS,
    SUPER_MULTI_EVAL_EXPERIMENT_IDS,
    V12_MULTI_EVAL_EXPERIMENT_IDS,
    WHISPERER_LINUX_EXPERIMENT_IDS,
)
from log_guard.experiments.baseline_filtered import run_baseline_filtered
from log_guard.experiments.baseline_gemini import run_baseline_gemini
from log_guard.experiments.baseline_ollama import (
    run_baseline_ollama_llama32,
    run_baseline_ollama_llama32_v2,
    run_baseline_ollama_phi,
    run_baseline_ollama_phi_v2,
)
from log_guard.experiments.compression_v04 import run_compression_v04
from log_guard.experiments.compression_v05 import run_local_evidence_then_gemini
from log_guard.experiments.compression_v06 import run_compression_v06
from log_guard.experiments.compression_v012 import run_compression_v012
from log_guard.experiments.compression_v013 import run_compression_v013
from log_guard.experiments.compression_v014 import run_compression_v014
from log_guard.experiments.compression_v015 import run_compression_v015
from log_guard.experiments.compression_v016 import run_compression_v016
from log_guard.experiments.compression_v017 import run_compression_v017
from log_guard.experiments.compression_v018 import run_compression_v018
from log_guard.experiments.compression_v019 import run_compression_v019
from log_guard.experiments.compression_v020 import run_compression_v020
from log_guard.experiments.compression_v021 import run_compression_v021
from log_guard.experiments.compression_v022 import run_compression_v022
from log_guard.experiments.compression_v023 import run_compression_v023
from log_guard.experiments.drain import run_drain
from log_guard.experiments.drain_combo import (
    run_drain_filtered_lowsim,
    run_drain_filtered_masks,
    run_drain_simpler_anomaly,
)
from log_guard.experiments.drain_hdbscan import run_drain_hdbscan
from log_guard.experiments.headroom_baseline import run_headroom_log_baseline_gemini
from log_guard.experiments.logwhisperer_workflows import (
    run_logwhisperer_phi,
    run_logwhisperer_phi_distill,
    run_logwhisperer_phi_metrics,
    run_logwhisperer_phi_security,
)
from log_guard.experiments.ollama_mapreduce import (
    run_baseline_ollama_phi_chunked,
    run_llama_mapreduce_gemini,
    run_llama_mapreduce_gemini_v2,
    run_logwhisperer_phi_mapreduce,
)
from log_guard.experiments.simpler_anomaly import run_simpler_anomaly
from log_guard.eval.multi_eval import run_multi_eval_suite
from log_guard.session import ExperimentSession

RUNNERS = {
    "baseline_gemini": run_baseline_gemini,
    "drain": run_drain,
    "drain_hdbscan": run_drain_hdbscan,
    "simpler_anomaly": run_simpler_anomaly,
    "baseline_filtered": run_baseline_filtered,
    "baseline_ollama_phi": run_baseline_ollama_phi,
    "baseline_ollama_llama32": run_baseline_ollama_llama32,
    "logwhisperer_phi": run_logwhisperer_phi,
    "drain_simpler_anomaly": run_drain_simpler_anomaly,
    "drain_filtered_lowsim": run_drain_filtered_lowsim,
    "drain_filtered_masks": run_drain_filtered_masks,
    "llama_mapreduce_gemini": run_llama_mapreduce_gemini,
    "baseline_ollama_phi_v2": run_baseline_ollama_phi_v2,
    "baseline_ollama_llama32_v2": run_baseline_ollama_llama32_v2,
    "baseline_ollama_phi_chunked": run_baseline_ollama_phi_chunked,
    "llama_mapreduce_gemini_v2": run_llama_mapreduce_gemini_v2,
    "logwhisperer_phi_mapreduce": run_logwhisperer_phi_mapreduce,
    "logwhisperer_phi_metrics": run_logwhisperer_phi_metrics,
    "logwhisperer_phi_security": run_logwhisperer_phi_security,
    "logwhisperer_phi_distill": run_logwhisperer_phi_distill,
    "headroom_log_baseline_gemini": run_headroom_log_baseline_gemini,
}


RunnerFn = Callable[[dict[str, Any]], ExperimentSession]


def _run_experiment_list(
    exp_ids: list[str],
    *,
    eval_ids: list[str] | None = None,
    preliminary: bool = False,
    dry_run: bool = False,
) -> None:
    """Run experiments; when eval_ids set, each exp runs once per dataset."""
    for exp_id in exp_ids:
        targets: list[str | None] = list(eval_ids) if eval_ids else [None]
        for eval_id in targets:
            if eval_id is not None:
                logger.info("=== Running {} / eval {} ===", exp_id, eval_id)
                cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            else:
                logger.info("=== Running {} (default dataset 10.txt) ===", exp_id)
                cfg = EXPERIMENTS[exp_id]
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                label = f"{exp_id} / {eval_id}" if eval_id else exp_id
                logger.info("Completed {} → {}", label, session.run_dir)
            except Exception as exc:
                label = f"{exp_id} / {eval_id}" if eval_id else exp_id
                logger.exception("Failed {}: {}", label, exc)


def _run_v018_failed_probe_rerun(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id, eval_id in V18_FAILED_PROBE_RERUN:
        logger.info("=== v0.18 failed probe rerun {} / eval {} ===", exp_id, eval_id)
        cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
        try:
            session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
            logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
        except Exception as exc:
            logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_multi_eval_batch(
    suite_name: str,
    exp_ids: list[str],
    *,
    preliminary: bool,
    dry_run: bool,
) -> None:
    for exp_id in exp_ids:
        logger.info("=== Multi-eval {} / {} ===", suite_name, exp_id)
        try:
            session = run_multi_eval_suite(
                exp_id,
                RUNNERS[exp_id],
                EXPERIMENTS[exp_id],
                suite_name=suite_name,
                preliminary=preliminary,
                dry_run=dry_run,
            )
            logger.info("Completed {} → {}", exp_id, session.run_dir)
        except Exception as exc:
            logger.exception("Failed {}: {}", exp_id, exc)


def _run_super_multi_eval_smoke(
    exp_ids: list[str],
    *,
    preliminary: bool,
    dry_run: bool,
) -> None:
    for exp_id in exp_ids:
        logger.info("=== super_multi_eval_smoke / {} ===", exp_id)
        try:
            session = run_multi_eval_suite(
                exp_id,
                RUNNERS[exp_id],
                EXPERIMENTS[exp_id],
                suite_name="super_multi_eval_smoke",
                preliminary=preliminary,
                dry_run=dry_run,
            )
            logger.info("Completed {} → {}", exp_id, session.run_dir)
        except Exception as exc:
            logger.exception("Failed {}: {}", exp_id, exc)


def _make_v04_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v04(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


def _make_v05_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_local_evidence_then_gemini(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v04_id in V04_EXPERIMENT_IDS:
    RUNNERS[_v04_id] = _make_v04_runner(_v04_id)

for _v05_id in V05_EXPERIMENT_IDS:
    RUNNERS[_v05_id] = _make_v05_runner(_v05_id)

def _make_v06_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v06(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v06_id in V06_EXPERIMENT_IDS:
    RUNNERS[_v06_id] = _make_v06_runner(_v06_id)

for _v07_id in V07_EXPERIMENT_IDS:
    # v0.7 uses the existing pipeline runner (compression_v06) for now.
    RUNNERS[_v07_id] = _make_v06_runner(_v07_id)

for _v08_id in V08_EXPERIMENT_IDS:
    # v0.8 uses the v0.4 pipeline runner (pipeline stages + prompt variants).
    RUNNERS[_v08_id] = _make_v04_runner(_v08_id)

for _v09_id in V09_EXPERIMENT_IDS:
    RUNNERS[_v09_id] = _make_v06_runner(_v09_id)

for _v10_id in V10_EXPERIMENT_IDS:
    RUNNERS[_v10_id] = _make_v06_runner(_v10_id)

for _v11_id in V11_EXPERIMENT_IDS:
    RUNNERS[_v11_id] = _make_v06_runner(_v11_id)


def _make_v12_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v012(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v12_id in V12_EXPERIMENT_IDS:
    RUNNERS[_v12_id] = _make_v12_runner(_v12_id)


def _make_v13_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v013(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v13_id in V13_EXPERIMENT_IDS:
    RUNNERS[_v13_id] = _make_v13_runner(_v13_id)


def _run_v013_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V13_EXPERIMENT_IDS:
        for eval_id in V13_PROBE_EVAL_IDS:
            logger.info("=== v0.13 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v14_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v014(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v14_id in V14_EXPERIMENT_IDS:
    RUNNERS[_v14_id] = _make_v14_runner(_v14_id)


def _run_v014_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V14_EXPERIMENT_IDS:
        for eval_id in V14_PROBE_EVAL_IDS:
            logger.info("=== v0.14 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v15_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v015(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v15_id in V15_EXPERIMENT_IDS:
    RUNNERS[_v15_id] = _make_v15_runner(_v15_id)


def _run_v015_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V15_EXPERIMENT_IDS:
        for eval_id in V15_PROBE_EVAL_IDS:
            logger.info("=== v0.15 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v16_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v016(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v16_id in V16_EXPERIMENT_IDS:
    RUNNERS[_v16_id] = _make_v16_runner(_v16_id)


def _run_v016_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V16_EXPERIMENT_IDS:
        for eval_id in V16_PROBE_EVAL_IDS:
            logger.info("=== v0.16 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v17_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v017(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v17_id in V17_EXPERIMENT_IDS:
    RUNNERS[_v17_id] = _make_v17_runner(_v17_id)


def _run_v017_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V17_EXPERIMENT_IDS:
        for eval_id in V17_PROBE_EVAL_IDS:
            logger.info("=== v0.17 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v18_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v018(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v18_id in V18_EXPERIMENT_IDS:
    RUNNERS[_v18_id] = _make_v18_runner(_v18_id)


def _run_v018_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V18_EXPERIMENT_IDS:
        for eval_id in V18_PROBE_EVAL_IDS:
            logger.info("=== v0.18 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v018_new_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V18_NEW_OR_FIXED_IDS:
        for eval_id in V18_PROBE_EVAL_IDS:
            logger.info("=== v0.18 new {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v018_new_experiment_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V18_NEW_EXPERIMENT_PROBE_IDS:
        for eval_id in V18_PROBE_EVAL_IDS:
            logger.info("=== v0.18 new experiment {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v018_linux_kv_buffer_rerun(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V18_LINUX_KV_BUFFER_RERUN_IDS:
        for eval_id in ["linux"]:
            logger.info("=== v0.18 linux kv rerun {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v19_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v019(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v19_id in V19_EXPERIMENT_IDS:
    RUNNERS[_v19_id] = _make_v19_runner(_v19_id)


def _run_v019_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V19_EXPERIMENT_IDS:
        for eval_id in V19_PROBE_EVAL_IDS:
            logger.info("=== v0.19 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v019_new_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V19_NEW_EXPERIMENT_IDS:
        for eval_id in V19_PROBE_EVAL_IDS:
            logger.info("=== v0.19 new {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v019_cross_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V19_CROSS_RUN_EXPERIMENT_IDS:
        for eval_id in V19_PROBE_EVAL_IDS:
            logger.info("=== v0.19 cross-run {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id, "topic": "v0.19"}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _make_v20_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        if exp_cfg.get("value_extract"):
            return run_compression_v018(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)
        return run_compression_v020(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v20_id in V20_EXPERIMENT_IDS + V20_NEW_EXPERIMENT_IDS:
    RUNNERS[_v20_id] = _make_v20_runner(_v20_id)


def _make_v21_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v021(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


def _make_v22_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v022(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v21_id in V21_EXPERIMENT_IDS:
    if _v21_id == "v21_full_pipe_baseline_v2":
        RUNNERS[_v21_id] = _make_v22_runner(_v21_id)
    else:
        RUNNERS[_v21_id] = _make_v21_runner(_v21_id)


for _v22_id in V22_EXPERIMENT_IDS:
    RUNNERS[_v22_id] = _make_v22_runner(_v22_id)


def _make_v23_runner(exp_id: str):
    def _runner(exp_cfg: dict[str, Any], *, preliminary: bool = False, dry_run: bool = False) -> ExperimentSession:
        return run_compression_v023(exp_id, exp_cfg, preliminary=preliminary, dry_run=dry_run)

    return _runner


for _v23_id in V23_EXPERIMENT_IDS:
    RUNNERS[_v23_id] = _make_v23_runner(_v23_id)


def _run_v022_full_pipe_kv(*, preliminary: bool, dry_run: bool) -> None:
    _run_v023_probe_batch(V22_FULL_PIPE_KV_RUNS, preliminary=preliminary, dry_run=dry_run)


def _run_v023_probe_batch(
    runs: list[tuple[str, str]],
    *,
    preliminary: bool,
    dry_run: bool,
) -> None:
    for exp_id, eval_id in runs:
        logger.info("=== v0.23 {} / eval {} ===", exp_id, eval_id)
        cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
        try:
            session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
            logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
        except Exception as exc:
            logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v023_smoke(*, preliminary: bool, dry_run: bool) -> None:
    _run_v023_probe_batch(V23_SMOKE_RUNS, preliminary=preliminary, dry_run=dry_run)


def _run_v023_length_validation(*, preliminary: bool, dry_run: bool) -> None:
    _run_v023_probe_batch(V23_VALIDATION_RUNS, preliminary=preliminary, dry_run=dry_run)


def _run_v022_probe_batch(
    exp_ids: list[str],
    eval_ids: list[str],
    *,
    preliminary: bool,
    dry_run: bool,
) -> None:
    for exp_id in exp_ids:
        for eval_id in eval_ids:
            logger.info("=== v0.22 {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v022_chars_smoke(*, preliminary: bool, dry_run: bool) -> None:
    _run_v022_probe_batch(V22_SMOKE_EXPERIMENT_IDS, ["10"], preliminary=preliminary, dry_run=dry_run)


def _run_v022_chars_ablation(*, preliminary: bool, dry_run: bool) -> None:
    _run_v022_probe_batch(V22_EXPERIMENT_IDS, V22_PROBE_EVAL_IDS, preliminary=preliminary, dry_run=dry_run)


def _run_v022_baseline_reeval(*, preliminary: bool, dry_run: bool) -> None:
    _run_v022_probe_batch(
        ["chars_v22_baseline"],
        V22_BASELINE_REEVAL_EVAL_IDS,
        preliminary=preliminary,
        dry_run=dry_run,
    )
    _run_v022_probe_batch(
        ["chars_v22_mid_orphan_chars_only"],
        ["10"],
        preliminary=preliminary,
        dry_run=dry_run,
    )


def _run_v021_probe_batch(
    exp_ids: list[str],
    eval_ids: list[str],
    *,
    preliminary: bool,
    dry_run: bool,
) -> None:
    for exp_id in exp_ids:
        for eval_id in eval_ids:
            logger.info("=== v0.21 {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v021_prior_validation(*, preliminary: bool, dry_run: bool) -> None:
    _run_v021_probe_batch(V21_STAGE0_IDS + V21_STAGE1_IDS, V21_PROBE_EVAL_IDS, preliminary=preliminary, dry_run=dry_run)
    _run_v021_probe_batch(V21_STAGE2_IDS, V21_PROBE_EVAL_IDS, preliminary=preliminary, dry_run=dry_run)
    _run_v021_probe_batch(
        ["v21_full_pipe_baseline"],
        ["docker_merge_failed"],
        preliminary=preliminary,
        dry_run=dry_run,
    )


def _run_v020_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V20_EXPERIMENT_IDS:
        for eval_id in V20_PROBE_EVAL_IDS:
            logger.info("=== v0.20 probe {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def _run_v020_new_probe_batch(*, preliminary: bool, dry_run: bool) -> None:
    for exp_id in V20_NEW_EXPERIMENT_IDS:
        for eval_id in V20_PROBE_EVAL_IDS:
            logger.info("=== v0.20 new {} / eval {} ===", exp_id, eval_id)
            cfg = {**EXPERIMENTS[exp_id], "eval_id": eval_id}
            try:
                session = RUNNERS[exp_id](cfg, preliminary=preliminary, dry_run=dry_run)
                logger.info("Completed {} / {} → {}", exp_id, eval_id, session.run_dir)
            except Exception as exc:
                logger.exception("Failed {} / {}: {}", exp_id, eval_id, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="LogGuard experiment runner")
    parser.add_argument(
        "exp_id",
        choices=[
            *ALL_EXPERIMENT_IDS,
            "all",
            "all_v0.1",
            "all_v0.2",
            "all_v0.3",
            "all_v0.4",
            "all_v0.5",
            "all_v0.6",
            "all_v0.7",
            "all_v0.8",
            "all_v0.9",
            "all_v0.10",
            "all_v0.11",
            "all_v0.12",
            "all_v0.13",
            "all_v0.13_probe",
            "all_v0.14",
            "all_v0.14_probe",
            "all_v0.15",
            "all_v0.15_probe",
            "all_v0.16",
            "all_v0.16_probe",
            "all_v0.17",
            "all_v0.17_probe",
            "all_v0.18",
            "all_v0.18_probe",
            "all_v0.18_new_probe",
            "all_v0.18_new_experiment_probe",
            "all_v0.18_linux_kv_buffer_rerun",
            "all_v0.18_failed_probe_rerun",
            "all_v0.19",
            "all_v0.19_probe",
            "all_v0.19_new_probe",
            "all_v0.19_cross_probe",
            "all_v0.20",
            "all_v0.20_probe",
            "all_v0.20_new_probe",
            "all_v0.21_prior_validation",
            "all_v0.21_stage0",
            "all_v0.21_stage1",
            "all_v0.21_stage2",
            "all_v0.22_chars_smoke",
            "all_v0.22_chars_ablation",
            "all_v0.22_baseline_reeval",
            "all_v0.22_full_pipe_kv",
            "all_v0.23_smoke",
            "all_v0.23_length_validation",
            "all_multi_eval",
            "all_multi_eval_loghub",
            "all_multi_eval_v012",
            "all_multi_eval_v012_loghub",
            "all_headroom_probe",
            "all_whisperer_linux",
            "all_super_multi_eval",
            "super_multi_eval_smoke_baseline_gemini",
            "all_super_multi_eval_smoke",
        ],
        help="Experiment ID, batch (all_v0.*), or multi-eval suite batches",
    )
    parser.add_argument("--preliminary", action="store_true", help="Smoke run on truncated input")
    parser.add_argument("--dry-run", action="store_true", help="Print config sizes, no API calls")
    parser.add_argument(
        "--eval-id",
        action="append",
        dest="eval_ids",
        metavar="ID",
        help="Dataset eval id (e.g. 10, linux). Repeat for multiple. "
        "Results go to results/{topic}/{exp_id}/{eval_id}/{timestamp}/",
    )
    args = parser.parse_args()

    if args.exp_id == "all":
        exp_ids = ALL_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.1":
        exp_ids = V01_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.2":
        exp_ids = V02_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.3":
        exp_ids = V03_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.4":
        exp_ids = V04_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.5":
        exp_ids = V05_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.6":
        exp_ids = V06_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.7":
        exp_ids = V07_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.8":
        exp_ids = V08_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.9":
        exp_ids = V09_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.10":
        exp_ids = V10_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.11":
        exp_ids = V11_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.12":
        exp_ids = V12_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.13":
        exp_ids = V13_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.13_probe":
        _run_v013_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.14":
        exp_ids = V14_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.14_probe":
        _run_v014_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.15":
        exp_ids = V15_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.15_probe":
        _run_v015_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.16":
        exp_ids = V16_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.16_probe":
        _run_v016_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.17":
        exp_ids = V17_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.17_probe":
        _run_v017_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.18":
        exp_ids = V18_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.18_probe":
        _run_v018_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.18_new_probe":
        _run_v018_new_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.18_new_experiment_probe":
        _run_v018_new_experiment_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.18_linux_kv_buffer_rerun":
        _run_v018_linux_kv_buffer_rerun(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.18_failed_probe_rerun":
        _run_v018_failed_probe_rerun(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.19":
        exp_ids = V19_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.19_probe":
        _run_v019_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.19_new_probe":
        _run_v019_new_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.19_cross_probe":
        _run_v019_cross_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.20":
        exp_ids = V20_EXPERIMENT_IDS
    elif args.exp_id == "all_v0.20_probe":
        _run_v020_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.20_new_probe":
        _run_v020_new_probe_batch(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.21_prior_validation":
        _run_v021_prior_validation(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.21_stage0":
        _run_v021_probe_batch(V21_STAGE0_IDS, V21_PROBE_EVAL_IDS, preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.21_stage1":
        _run_v021_probe_batch(V21_STAGE1_IDS, V21_PROBE_EVAL_IDS, preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.21_stage2":
        _run_v021_probe_batch(V21_STAGE2_IDS, V21_PROBE_EVAL_IDS, preliminary=args.preliminary, dry_run=args.dry_run)
        _run_v021_probe_batch(
            ["v21_full_pipe_baseline"],
            ["docker_merge_failed"],
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_v0.22_chars_smoke":
        _run_v022_chars_smoke(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.22_chars_ablation":
        _run_v022_chars_ablation(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.22_baseline_reeval":
        _run_v022_baseline_reeval(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.22_full_pipe_kv":
        _run_v022_full_pipe_kv(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.23_smoke":
        _run_v023_smoke(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_v0.23_length_validation":
        _run_v023_length_validation(preliminary=args.preliminary, dry_run=args.dry_run)
        return
    elif args.exp_id == "all_multi_eval":
        _run_multi_eval_batch(
            "kaggle_ml",
            MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_multi_eval_loghub":
        _run_multi_eval_batch(
            "loghub_sample",
            LOGHUB_MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_multi_eval_v012":
        _run_multi_eval_batch(
            "kaggle_ml",
            V12_MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_multi_eval_v012_loghub":
        _run_multi_eval_batch(
            "loghub_sample",
            V12_MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_headroom_probe":
        _run_multi_eval_batch(
            "headroom_probe",
            HEADROOM_PROBE_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_whisperer_linux":
        _run_multi_eval_batch(
            "whisperer_linux",
            WHISPERER_LINUX_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_super_multi_eval":
        _run_multi_eval_batch(
            "super_multi_eval",
            SUPER_MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "super_multi_eval_smoke_baseline_gemini":
        _run_super_multi_eval_smoke(
            ["baseline_gemini"],
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    elif args.exp_id == "all_super_multi_eval_smoke":
        _run_super_multi_eval_smoke(
            SUPER_MULTI_EVAL_EXPERIMENT_IDS,
            preliminary=args.preliminary,
            dry_run=args.dry_run,
        )
        return
    else:
        exp_ids = [args.exp_id]

    _run_experiment_list(
        exp_ids,
        eval_ids=args.eval_ids if args.eval_ids else ["10", "linux"],
        preliminary=args.preliminary,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
