"""Terminal-Bench task presets and registry keys."""

from __future__ import annotations

TB_TOPIC = "terminal_bench"
TB_DATASET = "terminal-bench/terminal-bench-2-1"

# Harbor TB 2.1 task names (package org/task format).
# Spec smoke names (hello-world, broken-python, pandas-etl) are not in TB 2.1.
SMOKE_TASKS: tuple[str, ...] = (
    "terminal-bench/write-compressor",
    "terminal-bench/build-cython-ext",
    "terminal-bench/regex-log",
)

# active-cli installs a Python wheel; skip images without python3 (write-compressor, regex-log).
ACTIVE_CLI_SMOKE_TASKS: tuple[str, ...] = (
    "terminal-bench/build-cython-ext",
)

ARCH_BASELINE = "baseline_gemini"
ARCH_V23 = "v23_full_pipe_baseline_v3"
ARCH_V23_ACTIVE_CLI = "v23_active_cli_baseline_v3"

COMPRESSION_MODE_PASSIVE = "passive"
COMPRESSION_MODE_ACTIVE_CLI = "active-cli"

TB_ARCHITECTURES: tuple[str, ...] = (ARCH_BASELINE, ARCH_V23, ARCH_V23_ACTIVE_CLI)

# Hardcoded hypotheses saved with every TB run (experimentation-rules).
TB_HYPOTHESES: dict[str, list[str]] = {
    ARCH_BASELINE: [
        "Raw terminal stdout to Gemini is the control ceiling for task resolution.",
        "Short commands stay cheap; no Log Guard overhead.",
    ],
    ARCH_V23: [
        "Passive v23 compression preserves task-critical signals on tracebacks/warnings.",
        "Length routing skips inner distill on stdout <3k chars (ls, git status).",
        "MEDIUM/FULL single-command dumps still trigger distill without cross-step state.",
    ],
    ARCH_V23_ACTIVE_CLI: [
        "Agent must invoke `uv run lg run` per release .cursorrules; no passive intercept.",
        "Bash tool returns raw stdout unless the agent typed lg; compression is agent-driven.",
        "LOGGUARD_HOME artifacts and telemetry are harvested into host ~/.logguard after trial.",
    ],
}

CORE_TASKS: tuple[str, ...] = (
    # 1. Compilation & Dependency
    "terminal-bench/build-cython-ext",
    "terminal-bench/compile-compcert",
    "terminal-bench/build-pmars",
    "terminal-bench/make-doom-for-mips",
    
    # 2. Deep Debugging & Logic
    "terminal-bench/fix-code-vulnerability",
    "terminal-bench/fix-ocaml-gc",
    "terminal-bench/modernize-scientific-stack",
    "terminal-bench/cobol-modernization",
    
    # 3. ML & Training Loops
    "terminal-bench/train-fasttext",
    "terminal-bench/torch-pipeline-parallelism",
    "terminal-bench/torch-tensor-parallelism",
    "terminal-bench/caffe-cifar-10",
    
    # 4. Tabular, Regex & Text Processing
    "terminal-bench/regex-log",
    "terminal-bench/regex-chess",
    "terminal-bench/log-summary-date-ranges",
    "terminal-bench/financial-document-processor",
    
    # 5. Concurrency & Crashes
    "terminal-bench/cancel-async-tasks",
    "terminal-bench/custom-memory-heap-crash",
    "terminal-bench/crack-7z-hash",
    "terminal-bench/path-tracing",
    
    # 6. Server & Database
    "terminal-bench/nginx-request-logging",
    "terminal-bench/db-wal-recovery",
    "terminal-bench/configure-git-webserver",
    "terminal-bench/sqlite-db-truncate",
)
