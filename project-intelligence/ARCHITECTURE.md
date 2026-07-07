# LogGuard — Architecture Invariants

- **Scope:** eval logs `data/eval_1/raw/{eval_id}.txt`; gold at `data/eval_1/gold/`.
- **CLI default eval:** no `--eval-id` → run `10` and `linux`.
- **Results path:** `results/<topic>/<exp_id>/<eval_id>/<UTC_timestamp>/`.
- **Artifacts (always):** `config.json`, `metrics.json`, `distillation.md` (incl. dry-run), `intermediate/01…08_*.txt`.
- **Pipeline order:** soft → trace → KV extract (FULL) → mid bracket-strip → inplace sanitize → ghost → distill → assemble.
- **Routing (>3k vs ≤3k):** `needs_inplace_sanitize` on MEDIUM/FULL/legacy GHOST_ONLY+; ghost on **all** routes (severe cluster mask); ≤3k logs skip inplace, ghost-only compression.
- **Inplace sanitize (`inplace_sanitize.py`):** delete (not mask) hosts, IPs, timestamps, hex, `\b\d{5,}\b`; strip `[]{}()` chars; preserve `[T#]`, `[#N]`, `[×N]`.
- **Ghost cluster copy:** mask hostnames → `HOST` token **before** punct strip; delete all digits; RLE on **original** lines.
- **Ghost timeline:** single-line `[×N]` RLE first; then shortest multi-line `Sequence:` (pairs→triples→…).
- **Trace payload:** `[TN] ErrorType` only; reinjection **replaces** placeholder line (no duplicate).
- **KV:** max 10 groups total; `finalize_records_for_blocks` → one merged hash per block; `merge_block_hashes=True` on `block_heading_params` paste.
- **No drain-KV merge** on v2/v3 baselines (inplace deletes replace mask extraction).
- **Mid post-extract:** strip `[]{}()` + box/emoji only; **never** drop lines.
- **Summarizer:** preserve `[T#]` only; `block_heading_params` appends single merged `Extracted Values:` per `### Block N`.
- **Terminal-Bench (live):** `results/terminal_bench/<suite>/<architecture>/<UTC_timestamp>/`; one `trajectory.jsonl` per task under `intermediate/<task>/`; stateless `compress_terminal_stdout()` after each bash step; dry-run via `scripts/run_terminal_bench.py smoke --dry-run`.
- **lg CLI (`log_guard.lg`):** agent-facing `lg run|read|raw|get|stats|history|debug`; header `[LogGuard:xxxx]`; storage at `~/.logguard/runs/<id>/` with `intermediate/` debug snapshots; production release at `releases/log-guard-v1.0.0/` (v3 engine only, no experiment harness).
