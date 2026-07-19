"""Programmatic Harbor execution with resume support."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from harbor.models.environment_type import EnvironmentType
from harbor.job import Job
from harbor.models.job.config import DatasetConfig, JobConfig
from harbor.models.trial.config import AgentConfig, EnvironmentConfig
from log_guard.session import RESULTS_ROOT
from log_guard.terminal_bench.constants import ARCH_V23, TB_DATASET
from log_guard.terminal_bench.active_cli import COMPRESSION_MODE_ACTIVE_CLI, LOGGUARD_HOME_CONTAINER
from log_guard.terminal_bench.harvest import harvest_harbor_job

load_dotenv()

# TB 2.1 package uses org/task names; spec smoke tasks are not in this dataset.
LIVE_SMOKE_TASKS: tuple[str, ...] = (
    "terminal-bench/write-compressor",
    "terminal-bench/build-cython-ext",
    "terminal-bench/regex-log",
)

AGENT_IMPORT = "log_guard.terminal_bench.agent:LogGuardGeminiAgent"
DEFAULT_MODEL = "gemini-3.1-flash-lite"


def _agent_env(*, compression_mode: str = "passive") -> dict[str, str]:
    env: dict[str, str] = {}
    for key in ("GOOGLE_API_KEY", "GOOGLE_API_KEY2", "GEMINI_API_KEY"):
        val = os.environ.get(key, "").strip()
        if val:
            env[key] = val
    if compression_mode == COMPRESSION_MODE_ACTIVE_CLI:
        env["LOGGUARD_HOME"] = LOGGUARD_HOME_CONTAINER
        env["LOGGUARD_TB_MODE"] = COMPRESSION_MODE_ACTIVE_CLI
        # .cursorrules tell the agent to use `uv run lg run`; uv lives under /tmp/uv/bin.
        env["PATH"] = "/usr/local/bin:/tmp/uv/bin:" + env.get("PATH", "/usr/bin:/bin")
    return env


def _harbor_jobs_root(suite: str, architecture: str) -> Path:
    return RESULTS_ROOT / "terminal_bench" / "_harbor_jobs" / suite / architecture


def _resolve_resume_job_dir(
    *,
    resume_job_dir: Path | None,
) -> Path | None:
    """Resume only when explicitly requested (avoids reusing finished jobs)."""
    if resume_job_dir and resume_job_dir.is_dir():
        return resume_job_dir.resolve()
    return None


async def run_live_harbor_async(
    *,
    suite: str = "smoke",
    architecture: str = ARCH_V23,
    tasks: list[str] | None = None,
    preliminary: bool = True,
    n_concurrent: int = 1,
    k_attempts: int = 1,
    model: str = DEFAULT_MODEL,
    parser_model: str | None = None,
    resume_job_dir: Path | None = None,
    max_job_retries: int = 3,
    retry_wait_sec: int = 60,
    compression_mode: str = "passive",
    force_lg: bool = False,
    max_iterations: int = 30,
) -> Path:
    last_exc: BaseException | None = None
    for attempt in range(1, max_job_retries + 1):
        try:
            return await _run_live_harbor_once(
                suite=suite,
                architecture=architecture,
                tasks=tasks,
                preliminary=preliminary,
                n_concurrent=n_concurrent,
                k_attempts=k_attempts,
                model=model,
                parser_model=parser_model,
                resume_job_dir=resume_job_dir,
                compression_mode=compression_mode,
                force_lg=force_lg,
                max_iterations=max_iterations,
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            retryable = any(
                token in msg
                for token in ("apierror", "500", "503", "400", "429", "internal", "unavailable")
            )
            if not retryable or attempt >= max_job_retries:
                raise
            logger.warning(
                "Harbor job failed (attempt {}/{}): {} — waiting {}s",
                attempt,
                max_job_retries,
                exc,
                retry_wait_sec,
            )
            await asyncio.sleep(retry_wait_sec)
    raise RuntimeError("Harbor job failed") from last_exc


async def _run_live_harbor_once(
    *,
    suite: str = "smoke",
    architecture: str = ARCH_V23,
    tasks: list[str] | None = None,
    preliminary: bool = True,
    n_concurrent: int = 1,
    k_attempts: int = 1,
    model: str = DEFAULT_MODEL,
    parser_model: str | None = None,
    resume_job_dir: Path | None = None,
    compression_mode: str = "passive",
    force_lg: bool = False,
    max_iterations: int = 30,
) -> Path:
    task_list = list(tasks) if tasks else None
    jobs_dir = _harbor_jobs_root(suite, architecture)

    existing = _resolve_resume_job_dir(resume_job_dir=resume_job_dir)
    if existing:
        jobs_dir = existing.parent
        job_name = existing.name
    else:
        job_name = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    config = JobConfig(
        job_name=job_name,
        jobs_dir=jobs_dir,
        n_attempts=k_attempts,
        n_concurrent_trials=n_concurrent,
        quiet=False,
        debug=False,
        # gemma + thinking=high often exceeds Harbor's 900s default agent budget
        agent_timeout_multiplier=2.0,
        agent_setup_timeout_multiplier=4.0,
        environment=EnvironmentConfig(type=EnvironmentType.DOCKER),
        agents=[
            AgentConfig(
                import_path=AGENT_IMPORT,
                model_name=model,
                env=_agent_env(compression_mode=compression_mode),
                kwargs={
                    "architecture": architecture,
                    "preliminary": preliminary,
                    "compress_dry_run": False,
                    "max_iterations": max_iterations,
                    "parser_model": parser_model,
                    "compression_mode": compression_mode,
                    "force_lg": force_lg,
                },
            )
        ],
        datasets=[
            DatasetConfig(
                name=TB_DATASET,
                task_names=task_list,
            )
        ],
    )

    logger.info(
        "Starting Harbor live job={} tasks={} arch={} executor_model={} parser_model={} n={}",
        jobs_dir / job_name,
        task_list,
        architecture,
        model,
        parser_model or "(default)",
        n_concurrent,
    )
    job = await Job.create(config)
    result = await job.run()
    logger.info("Harbor job finished: {}", result.stats)

    job_dir = jobs_dir / job_name
    run_dir = harvest_harbor_job(
        job_dir=job_dir,
        architecture=architecture,
        suite=suite,
        tasks=task_list,
        preliminary=preliminary,
        live=True,
        executor_model=model,
        parser_model=parser_model,
        run_timestamp=job_name if job_name.endswith("Z") else None,
        compression_mode=compression_mode,
    )

    latest_ckpt = RESULTS_ROOT / "terminal_bench" / suite / architecture / "latest_checkpoint.json"
    latest_ckpt.parent.mkdir(parents=True, exist_ok=True)
    latest_ckpt.write_text(
        json.dumps(
            {
                "harbor_job_dir": str(job_dir.resolve()).replace("\\", "/"),
                "run_dir": str(run_dir.relative_to(RESULTS_ROOT)).replace("\\", "/"),
                "updated_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir


def run_live_harbor(**kwargs) -> Path:
    if sys.platform == "win32":
        return asyncio.run(run_live_harbor_async(**kwargs), loop_factory=asyncio.ProactorEventLoop)
    return asyncio.run(run_live_harbor_async(**kwargs))
