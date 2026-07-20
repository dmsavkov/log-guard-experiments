# LogGuard Experiments

> **Production release:** [`Log-Guard`](https://github.com/dmsavkov/Log-Guard) — standalone `lg` CLI v1.0.0. This repo is the R&D monorepo behind that release.

**Problem:** Agent and CI logs are too noisy for LLMs to reason over. This monorepo explores compression pipelines, eval harnesses, and distillation experiments that fed into the production package.

**Semantic log compression and deterministic distillation for LLM agents.**

## Overview

LogGuard compresses large noisy logs (Kaggle ML, syslog, CI/CD, AWS) into dense timelines and optional Gemini distillations. Deterministic stages strip ANSI/progress noise, collapse stack traces to `[TN] ErrorType` placeholders, extract JSON/KV out-of-band (Lark), delete high-entropy tokens in-place on long logs, and ghost-cluster repetitive lines into `[×N]` RLE.

## Quick Start

**Requirements:** Python 3.13.x (`>=3.13.5,<3.14`).

### Install `lg` (monorepo root — development)

```bash
git clone <repo>
cd log-guard
pip install -e .
```

Ensure the Python **Scripts** directory is on your `PATH` (Windows: `<venv>\Scripts` or `Python313\Scripts`; Unix: `~/.local/bin` or `<venv>/bin`).

Verify:

```bash
lg run --dry-run -- python -c "print('hello')"
# [LogGuard:abcd]
# hello
```

Optional: [uv](https://docs.astral.sh/uv/) for a locked dev environment (`uv sync --group dev`) — **not** required to run `lg`.

### Install standalone release (recommended for agent projects)

```bash
cd releases/log-guard-v1.0.0
pip install -e .
# ensure Python Scripts dir is on PATH, then:
lg run --dry-run -- python -c "print('hello')"
# [LogGuard:abcd]
# hello
```

Production-only package: v3 pipeline + `lg` CLI. No experiment harness. See [`releases/log-guard-v1.0.0/README.md`](releases/log-guard-v1.0.0/README.md).

### Install via legacy release wrapper (editable path dep)

Deprecated — use `releases/log-guard-v1.0.0` instead.

```bash
cd releases/log-guard
uv sync
uv run lg run echo hello
```

On Unix: `releases/log-guard/.venv/bin/lg run --dry-run uv run pytest -q`

Optional: `GOOGLE_API_KEY` in `.env` for live Gemini distill. Use `--dry-run` to skip the LLM.

```bash
lg run --dry-run pytest -q
lg raw <id>
```

### Experiment runner (research CLI)

```bash
export GOOGLE_API_KEY="your_api_key_here"

uv run python -m log_guard.cli v23_full_pipe_baseline_v3 --dry-run
uv run python -m log_guard.cli v23_full_pipe_baseline_v3
```

### lg CLI

| Command | Description |
|---------|-------------|
| `lg run <cmd...>` | Run command, compress output, print `[LogGuard:<id>]` + summary + `[full log <path>]` |
| `lg read <file>` | Compress a log file |
| `lg raw <id>` | Dump original uncompressed output |
| `lg get <id> <hashes...>` | Extract `[#N]` values from a prior run |
| `lg stats` | Session compression dashboard |
| `lg history` | Recent runs with preview and compression ratio |
| `lg debug <id> [file]` | List or print per-stage intermediate files |

### Command classification & routing differences (`run` vs `read`)

*   **`lg run <command...>` (Command Execution Mode):**
    *   Runs the command through the **Command Classifier** (`resolve_track`), which determines the appropriate optimization track based on the executable name (e.g. `RTK_FAST` for `ls`/`find`, `PYTEST_NATIVE` for test suites).
    *   If it maps to an RTK track and the `rtk` binary is present on `PATH` or vendor folders, LogGuard executes the command through the Rust Token Killer proxy under the hood for instant structural filtering.
*   **`lg read <file>` (Log Reader Mode):**
    *   Accepts a static text file path from the disk.
    *   Because it lacks an executable command, it **completely bypasses the Command Classifier and the RTK proxy**.
    *   It **always** routes raw text straight to the standard `FULL_PIPE` Python pipeline.

Agent rules template: [`releases/log-guard-v1.0.0/.cursorrules`](releases/log-guard-v1.0.0/.cursorrules).

**Do not use `lg run` for:** interactive TUIs (`vim`, `less`, `top`), dev servers (`uvicorn`, `npm run dev`), or shell pipelines (`--shell` runs full pipe but prefer native terminal for long-running processes).

**Storage:** `~/.logguard/<id>/raw.txt` (set `LOGGUARD_HOME` to override root).

### Testing

```bash
uv run pytest tests/lg/ -q          # lg CLI + pipeline tests
uv run pytest -q                    # full suite
```

**`--golden-update`** — optional pytest flag (see [`tests/conftest.py`](tests/conftest.py)). When passed, golden snapshot tests **write** the current pipeline output to `tests/golden/` instead of comparing against it. Use after intentional pipeline changes:

```bash
uv run pytest tests/lg/test_v23_golden_dry.py --golden-update
uv run pytest tests/test_golden_snapshots.py --golden-update
```

Without the flag, those tests **byte-compare** output to committed reference files and fail on any drift.

Self-contained release: [`releases/log-guard-v1.0.0/`](releases/log-guard-v1.0.0/).

## Project knowledge

All invariants and experiment history live in [`project-intelligence/`](project-intelligence/):

- [`ARCHITECTURE.md`](project-intelligence/ARCHITECTURE.md) — pipeline order, ghost vs inplace rules
- [`EXPERIMENTS.md`](project-intelligence/EXPERIMENTS.md) — experiment ledger

## Pipeline (v3 baseline)

1. **Soft clean** — ANSI, progress collapse, paths, entropy banners  
2. **Trace extract** — `[TN] Type` placeholders; full telegraphic in records  
3. **Value extract** (FULL route ≥10k chars) — Lark JSON/KV → `[#N]` pointers  
4. **Mid clean** — bracket char strip only (no line drops)  
5. **Inplace sanitize** (after extract, >3k) — delete hosts/IPs/long ints  
6. **Ghost projection** — cluster on masked copy; RLE then sequence collapse on originals  
7. **Distill** — `gemini-3.1-flash-lite`; judge `gemma-4-31b-it`

## Layout

- `src/log_guard/lg/` — agent CLI (`lg run`, storage, passthrough)
- `src/log_guard/preprocess/` — deterministic stages  
- `src/log_guard/experiments/` — orchestrators (`compression_v023.py`, …)  
- `experiments/registry.py` — experiment configs  
- `results/<topic>/<exp_id>/<eval_id>/<timestamp>/` — artifacts  

## License

MIT License
