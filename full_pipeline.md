# LogGuard Full Pipeline (v3) - Exhaustive Specification

This document provides a dry, exhaustive, and deterministic specification of the LogGuard `full_pipeline_v3` (as implemented in `v23_full_pipe_baseline_v3` and `compression_v023.py`).

**Scope:** compression stages after a command/file has already been routed to `full_pipe`. For pre-pipeline track routing (`passthrough` / `pytest_native` / RTK / Windows exec), see [`project-intelligence/ARCHITECTURE.md`](project-intelligence/ARCHITECTURE.md) (monorepo) or [`releases/log-guard-v1.0.0/docs/architecture.md`](releases/log-guard-v1.0.0/docs/architecture.md).

## 1. Length Routing (`pipe_config.py`)

Following initial character count calculations (post-trace extraction), logs are routed into execution tiers.

- **Thresholds (4-Tier v0.23):**
  - `< 1,500` chars: `VERY_SHORT`
  - `< 3,000` chars: `SHORT`
  - `< 10,000` chars: `MEDIUM`
  - `>= 10,000` chars: `FULL`
- **Routing Assignments:**
  - **Ghost Clustering:** Allowed universally on all routes. Mode is `"in_place"` for `FULL`, and `"drain_instructions_only"` for short logs (acts as a lightweight sequence compressor without blinding the agent to the actual inline values).
  - **In-place Sanitize:** Executed for `MEDIUM` and `FULL` (> 3,000 chars).
  - **Value Extract (KV/Lark):** Executed exclusively for `FULL`.
  - **LLM Distillation:** Executed for `MEDIUM` and `FULL` (> 3,000 chars). Smaller logs bypass the LLM and are directly returned to the agent.

---

## 2. Phase 1: Soft Clean (`soft_clean_v22.py`)

Executed conditionally if `skip_soft_clean` is false.

- **ANSI & Progress:** Strips ANSI escape codes. Collapses redundant terminal progress bars (`collapse_progress_blocks`) into a single state (e.g. `[Progress: 45%]`).
- **Prefix & Temporal Strip:** Removes timestamps, thread IDs, and standard log-level prefixes (`[INFO]`, etc.) from the start of lines.
- **Path Pruning:** Truncates absolute/long filesystem paths to short canonical forms.
- **Blob Truncation:** Target `[A-Za-z0-9+/=_-]{200,}` (base64/hashes) replaced with `[LONG_BLOB]`.
- **Entropy Scrubbing:** Detects and completely deletes words with extremely high Shannon entropy (e.g. randomly generated UUIDs or temp file names).
- **ASCII Art & Box Filters:**
  - Drops explicit ASCII art (`^[=\s*\\/Oo_\.\(\)\[\]\-]{8,}$|==\(\(={3,}\)\)==|^[Oo]\s+[Oo]/|\"-_{3,}-\"`).
  - Drops lines with `≥ 6` equals signs and `≤ 4` alphabetical characters.
  - Collapses decorative runs `([=*_~#\-])\1{2,}` to a single instance.
  - Masks Java GC logs (`\b\d+K->\d+K\(\d+K\)` to `<NUM>K...`).
  - Hex values `\b(0x)?[a-fA-F]{8,16}\b` replaced with `[HEX]`. Box chars `[\u2500-\u257f\u2580-\u259f]` and mojibake `\ufffd` deleted.
- **Whitespace:** Collapses multiple consecutive newlines (`\n\n\n`) into a single blank line and removes trailing spaces.

---

## 3. Phase 2: Stacktrace Extract (`stacktrace_extract.py`)

- **Pytest Blocks:** Extracts failure blocks; payload line is full telegraphic `pytest_failure: name | @file:line | > assert …`.
- **Warning handling:** moved to Phase 2b (`warning_handling.py`) after trace on lg full_pipe — not truncated inside stacktrace when `truncate_warnings=False`.
- **Traceback Capture:** Matches stack trace headers and inline exceptions.
- **Frame selection:** first user frame + last user frame + final raise site (max 3); telegraphic chain uses `U:` / `L:` labels.
- **Replacement:** `[T<id>] Type` in payload; full telegraphic in out-of-band records.

---

## 4. Phase 3: Value Extract (Lark/KV) (`value_extract_v18.py`)

Executed strictly for `FULL` routes (≥ 10,000 chars) to prevent parser failures. **Must run before any mid-stage or lexical cleaning** to prevent parser corruption.

- **Island Detection:** Filters standard text/timestamps. Aggregates contiguous lines resembling arrays/objects (brackets, quotes).
- **Parsing:** Attempts `json.loads` directly. Fallback to custom Lark LALR parser mapping `dict`, `list`, `tuple`, `string`, `number`, `null`, `true`, `false`.
- **Key-Value (KV) Extraction:**
  - Targets Equals (`(?<![\w.])([a-zA-Z_][\w.]*)\s*=\s*([^\s,;|]+)`) and Colon KV strings.
  - Discards pairs occurring > 25 times globally (spam prune).
  - Combines pure consecutive KV lines into one line delimited by `|`.
- **Replacement & Merging:** Replaces matched chunks with `[#N]`.
  - Target **≤10 hash groups total**, enforcing **≥10 keys per group** when feasible.
  - Dynamically scales down the number of groups for logs with small object counts (e.g., ≤100 total objects).
- **Finalization:** Splits log into `block_size` boundaries (anchoring approximately every 15k characters with intelligent breakpoints). Merges all isolated hash records inside blocks into unified dictionaries. Caps global groups to `max_hash_groups`.

---

## 5. Phase 4: Mid Clean (`mid_char_clean.py`)

Executed conditionally after Value Extract to strip grammar artifacts without dropping lines.

- **Protection:** Shields generated pointers `\[#\d+\]|\[T\d+\]|\[×\d+\]|\[PROGRESS\]` as `__PROT{i}__`.
- **Bruteforce Deletion:**
  - **CRITICAL INVARIANT:** Mid-stage "orphan line" cleaning (`v22_mid_orphan_lines`) is permanently **disabled**. Do not delete orphaned brackets (`{`, `[`, `]`); they are strictly required for Terraform parsing and structural boundaries.
  - Box drawings `[\u2500-\u257f\u2580-\u259f]|[━─]+`, emoji `[\U0001f300-\U0001f9ff\u2600-\u26ff\u2700-\u27bf]`, and mojibake deleted completely.
- **Restoration:** Collapses multispaces (`[ \t]+` -> `" "`) and restores protected pointers.

---

## 6. Phase 5: Inplace Sanitize (`inplace_sanitize.py`)

Executed after extraction for routes > 3,000 chars. Actively deletes/masks verbose variables to minimize token weight, creating a low-entropy "skeleton" for Ghost clustering.

- **Protection:** Masks `(\[#\d+\]|\[T\d+\]|\[×\d+\]|\[PROGRESS\])` pointers.
- **Sanitization Deletions (Replaced with Space or Mask):**
  - Hostnames (`\b[a-zA-Z0-9][a-zA-Z0-9.-]*\.[a-zA-Z]{2,}\b`)
  - IPv6 and IPv4 addresses (Replaced with `<IP>`)
  - Timestamps and Hex values (`\b0x[0-9a-fA-F]+\b`)
  - **Number Masking:** Replaced with `<NUM>`. Strictly uses negative lookarounds `(?<![a-zA-Z_])\d+(?![a-zA-Z_])` to prevent corrupting variable names (e.g., `gpu_0_temp` remains intact, while standalone `404` becomes `<NUM>`).
- **Line Collapse:** After deleting targets, collapses multispaces. If the resulting line is completely empty, it is deleted from the array. Protected tokens are restored.

---

## 7. Phase 6: Ghost Projection & RLE (`ghost_projection.py`)

Applies deterministic sequence-level semantic clustering and Run-Length Encoding.

- **Ghost Masking (`ghost_cluster_mask.py`):** Operates on a protected copy of the data.
  1. Replaces hostnames with `" HOST "`.
  2. Strips a massive array of special punctuation characters: `@, $, ^, &, ?, *, !, ;, ', ", ~, <, >, ., ,, |, \, /, №, #, -, =, _, +, :, /`.
  3. Deletes all digits (`\d`).
  4. Normalizes whitespaces.
- **Clustering (DRAIN):** Feeds masked "ghost" lines into DRAIN.
  - **Configuration:** `drain_sim_th=0.5` (Similarity threshold), `drain_depth=6` (Tree depth), `drain_extended_masks: True`.
  - **Word Splitting:** Drain splits tokens by `_` and `.`.
- **Sequence Collapse (`drain_dedup.py`):**
  - Phase 1: Emits single-line verbatim duplicates as `[×N] {raw line}`.
  - Phase 2: Detects multi-line sequential repetitions of CIDs (length 2 to `max_pattern_len`). Emits sequences as `[×N] Sequence:\n{raw_line_1}\n{raw_line_2}`.
- **Single-Line RLE (`rle.py`):** For streaming compression without sequence collapse. Count > 1 emits `[×N] {template}` along with first/last numerical summaries.

---

## 8. Phase 7: LLM Distillation & Assembly (`post_distill_assembly.py`)

If the route permits (`MEDIUM`/`FULL`) and dry-run is disabled:

- **Inference:** The dense payload is sent to Gemini (using the `stream_noun` prompt) for heavy prose summarization. The LLM is instructed to maintain line blocks as headers.
- **Assembly (Post-Processing):** 
  - Locates line blocks in LLM output.
  - Re-injects Out-of-band JSON/KV records under `### Block N` headings with precise syntax: `Params: [#N] (<first 5 keys here>)`.
  - Replaces `[T#]` markers with the full processed telegraphic trace dictionaries.
- **Judging:** Quality scored asynchronously by `gemma-4-31b-it`.
