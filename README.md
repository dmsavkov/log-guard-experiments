# LogGuard

**Semantic log compression and deterministic distillation for LLM agents.**

## Overview

LogGuard compresses large noisy logs (Kaggle ML, syslog, CI/CD, AWS) into dense timelines and optional Gemini distillations. Deterministic stages strip ANSI/progress noise, collapse stack traces to `[TN] ErrorType` placeholders, extract JSON/KV out-of-band (Lark), delete high-entropy tokens in-place on long logs, and ghost-cluster repetitive lines into `[×N]` RLE.

## Quick Start

```bash
uv sync
export GOOGLE_API_KEY="your_api_key_here"

# Dry-run (no LLM); defaults to eval 10 + linux
uv run python -m log_guard.cli v23_full_pipe_baseline_v3 --dry-run

# Full pipeline with distillation + judge
uv run python -m log_guard.cli v23_full_pipe_baseline_v3
```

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

- `src/log_guard/preprocess/` — deterministic stages  
- `src/log_guard/experiments/` — orchestrators (`compression_v023.py`, …)  
- `experiments/registry.py` — experiment configs  
- `results/<topic>/<exp_id>/<eval_id>/<timestamp>/` — artifacts  

## License

MIT License
