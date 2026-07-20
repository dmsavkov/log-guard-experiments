# LogGuard Experiments Ledger

---

## lg Windows exec / passthrough invariants (2026-07-20)

**Change (not an eval batch):** PowerShell cmdlet wrap + Git `usr\bin` Unix-tool resolve; RTK resolve/spawn failure → native fallback; `python -c` and JSON stdout → passthrough; Windows `python -c` shlex fallback for triple quotes. Documented in `ARCHITECTURE.md` / release `docs/architecture.md`.

**Metrics:** N/A (routing/exec correctness). Smoke: `Get-ChildItem`, `ls` (no PATH), `python -c` JSON; `tests/lg/test_windows_exec.py` + classify/runner/cli integration green.

---

## terminal_bench — Live smoke (preliminary dry-run)

**Hypothesis:** Stateless v23 passive interception compresses MEDIUM/FULL single-command dumps without inner distill on SHORT steps; baseline passes raw stdout.

**Setup:** `uv run python scripts/run_terminal_bench.py smoke --dry-run --arch both` — mock trajectories for `hello-world`, `broken-python`, `pandas-etl`; `trajectory.jsonl` per task.

| Architecture | Mode | Compression ratio (chars) | Notes |
| --- | --- | --- | --- |
| `baseline_gemini` | dry_run | 1.0 | passthrough all steps |
| `v23_full_pipe_baseline_v3` | dry_run | ~0.52 | broken-python MEDIUM 8k→2.9k; pandas-etl FULL 12k→6.2k; short steps VERY_SHORT |

**Takeaway:** Preliminary loop green (pytest + CLI). Live Harbor run on `write-compressor` completed (12 steps, 2 inner distills, 0.42 char compression ratio); task reward 0.0 (agent did not solve). Full 3-task smoke running.

| Run | Mode | Task | Steps | Compression | Passed |
| --- | --- | --- | --- | --- | --- |
| `20260706T213843Z` | live | write-compressor | 12 | 16842→7029 (0.42) | no |

---

## v0.1 — Original four pipelines

| ID              | Judge /15 |
| --------------- | --------: |
| baseline_gemini |        14 |
| simpler_anomaly |        14 |
| drain           |        10 |
| drain_hdbscan   |         8 |

---

## v0.2 — Filter, Drain, Ollama baselines

| ID                                    | Pipeline                      | Distill tok | Judge /15 | Verdict   |
| ------------------------------------- | ----------------------------- | ----------: | --------: | --------- |
| **baseline_filtered**                 | filter + gemini               |      18,170 |    **15** | Excellent |
| drain_simpler_anomaly                 | drain + anomaly + gemini      |      41,501 |    **14** | Excellent |
| drain_filtered_masks                  | filter + drain masks + gemini |   **5,824** |    **14** | Good      |
| drain_filtered_lowsim                 | filter + low sim_th + gemini  |       6,993 |        14 | Excellent |
| llama_mapreduce_gemini                | llama map + gemini reduce     |       2,568 |         5 | Poor      |
| baseline*ollama*\* / logwhisperer_phi | local phi/llama               |        est. |         0 | Poor      |

---

## v0.3 — Ollama ctx / LogWhisperer workflows (local distill)

| ID                          | Pipeline                     | Judge /15 | Notes                    |
| --------------------------- | ---------------------------- | --------: | ------------------------ |
| baseline_ollama_phi_chunked | phi map 400w → Gemini reduce |      9–10 | Best local path          |
| llama_mapreduce_gemini_v2   | llama map → Gemini reduce    |         9 | Map loses metrics        |
| baseline_ollama_llama32_v2  | llama 1b filtered            |         4 | Hallucinations           |
| baseline_ollama_phi_v2      | phi3 filtered + num_ctx      |         2 | CLI fallback ignored ctx |
| logwhisperer*phi*\*         | Custom phi prompts           |         0 | Task hijack              |

**Conclusion:** Local models not viable for this task; Gemini-only for distill.

---

## v0.4 — Deterministic compression + Gemini distill

**Theme:** LogPare-style Drain RLE, pre-Drain masking, path pruning, and prompt compaction — all preprocessing is deterministic; Gemini is the only distillation model.

### Shared architecture

```
raw 10.txt
  → log_prep.clean (Kaggle header strip, ANSI)
  → [optional stages from registry `stages` list]
  → compressed_payload.txt
  → gemini-3.1-flash-lite distill
  → gemma-4-31b-it judge
```

**Pipeline stages** (`src/log_guard/preprocess/pipeline.py`):

| Stage               | Module                 | What it does                                                                             |
| ------------------- | ---------------------- | ---------------------------------------------------------------------------------------- |
| `mask`              | `masking.py`           | Tensor → `TENSOR shape=…`, high-entropy blobs stripped, JSON → `JSON id=hash`            |
| `path_prune`        | `path_prune.py`        | `site-packages` / cwd → `[SITE-PACKAGES]` / `[WORKSPACE]`                                |
| `dedup`             | `dedup.py`             | Sliding-window Jaccard dedup (fuzzy repeats)                                             |
| `filter`            | `log_filter.py`        | Drop tqdm/progress, dup warnings; keep priority lines (pass_rate, traceback, …)          |
| `filter_aggressive` | `filter_aggressive.py` | Extra progress/entropy/trivial line drops                                                |
| `traceback_graph`   | `traceback_graph.py`   | Traceback blocks → `TRACE fn() -> … -> Error`                                            |
| `rle`               | `rle.py`               | Drain cluster stream → `RLE id=N count=M tpl="…" first=… last=…` on template transitions |
| `warn_err`          | `warn_err.py`          | Keep only compact WARN/ERR/METRIC lines                                                  |

**Drain profile training** (`use_drain_profile: true`): mine Drain on raw logs `1.txt`–`9.txt`, pre-warm miner, then RLE on `10.txt`.

**Tag vocabulary** (`src/log_guard/preprocess/vocab.py`): `RLE`, `METRIC`, `TRACE`, `TENSOR`, `ENTROPY`, `JSON`, `PATH`, `WARN`, `ERR`.

### v0.4 results (2026-06-30)

| ID                             | Pipeline stages                                          | Payload chars | Distill tok | Judge /15 | Verdict                               |
| ------------------------------ | -------------------------------------------------------- | ------------: | ----------: | --------: | ------------------------------------- |
| **mask_rle_gemini**            | mask → filter → rle                                      |        32,353 |  **14,990** |    **14** | Good                                  |
| drain_masks_rle_gemini         | filter → rle (extended masks)                            |        34,828 |      16,016 |    **14** | Good                                  |
| drain_profile_masks_rle_gemini | profile 1–9 → filter → rle                               |        34,739 |      15,913 |    **14** | Good                                  |
| rle_trained_gemini             | profile 1–9 → filter → rle                               |        34,739 |      15,903 |    **14** | Good                                  |
| first_last_n_rle_gemini        | filter → rle (sample params)                             |        34,828 |      15,953 |    **14** | Good                                  |
| filter_aggressive_gemini       | filter → filter_aggressive                               |        38,338 |      17,540 |    **14** | Excellent                             |
| path_prune_filter_gemini       | path_prune → filter                                      |        39,525 |      18,045 |    **14** | Good                                  |
| sliding_dedup_filter_gemini    | dedup → filter                                           |        37,641 |      17,369 |    **14** | Good                                  |
| compact_prompt_gemini          | filter (compact prompt)                                  |        39,741 |      17,653 |    **13** | Good                                  |
| rle_gemini                     | filter → rle                                             |        34,828 |      15,947 |    **13** | Good                                  |
| warn_err_only_gemini           | filter → warn_err                                        |     **6,945** |   **3,947** |    **12** | Good                                  |
| structured_compact_gemini      | filter → rle (structured prompt)                         |        34,828 |      15,371 |        10 | Needs Improvement                     |
| facts_first_gemini             | facts YAML + filter → rle (polish prompt)                |        37,091 |      16,402 |        10 | Needs Improvement                     |
| fewshot_compact_gemini         | filter (few-shot prompt)                                 |        39,741 |      17,340 |        10 | Needs Improvement                     |
| traceback_graph_rle_gemini     | filter → traceback_graph → rle                           |        34,828 |      15,926 |         8 | Needs Improvement                     |
| drain_lowsim_rle_gemini        | filter → rle (sim_th=0.35)                               |        36,110 |      16,485 |    **14** | Good                                  |
| drain_depth4_rle_gemini        | filter → rle (depth=4)                                   |        34,828 |      15,825 |        10 | Needs Improvement                     |
| rle_mapreduce_gemini           | filter → rle → deterministic segment map → Gemini reduce |        34,828 |           — |  _failed_ | API retries exhausted (multi-segment) |
| token_vocab_profile            | filter → rle (measurement only)                          |        34,828 |           — |         — | no judge                              |

### v0.4 conclusions

1. **RLE + extended masks** (`mask_rle_gemini`, `drain_masks_rle_gemini`) hits **14/15** at ~15k distill tokens vs **18k** for `baseline_filtered` — modest token savings, no quality gain to 15.
2. **warn_err_only_gemini** achieves **3.9k distill tokens** (smallest) but **12/15** — too aggressive; loses experiment narrative and hypotheses.
3. **Drain profile on 1–9** (`rle_trained_gemini`) matches hand-tuned masks (14/15) — sibling logs help template stability, not judge score.
4. **Prompt compaction** (structured/few-shot/facts-first) **hurts** completeness (10/15) — full distiller spec still needed for 14+.
5. **traceback_graph** on eval 10 adds little (few tracebacks); scored 8/15.
6. **Production path unchanged:** `baseline_filtered` (15/15) or `drain_filtered_masks` (14/15, ~5.8k tokens in v0.2 drain-payload mode).

**CLI:** `uv run python scripts/run.py all_v0.4`

---

## v0.5 — Local evidence extraction (phi/llama) + Gemini reduce

**Goal:** Use cheap local models (phi3 / llama1b) only as **verbatim evidence extractors** to improve the top-3 judge criteria (**faithfulness**, **error_coverage**, **completeness**) while lowering Gemini input. Reduce step is still Gemini.

### Architecture

```
cleaned_lines
  → deterministic compression pipeline (mask/filter/rle + optional warn_err + optional priority appendix)
  → chunk into ~6k-char segments
  → local_ollama_map: evidence JSON (verbatim-only)
  → gemini_reduce: distill evidence JSON into LogGuard surrogate
  → gemma_judge
```

**Extractor contract** (`ollama_evidence_extractor_system` in `prompts.py`):

- output strict JSON `{metrics[], events[], errors[]}`
- every `evidence` field must be copied verbatim from the segment (no inference)

### v0.5 results (2026-06-30)

| ID                                     | Local map model | Compression stages                      | Reduce | Judge /15 | Notes                                                                |
| -------------------------------------- | --------------- | --------------------------------------- | ------ | --------: | -------------------------------------------------------------------- |
| phi_evidence_rle_reduce_gemini         | phi3:3.8b       | mask → filter → rle + priority appendix | gemini |    **10** | Faithfulness 3/3, but completeness 1/3 (captured only one pass_rate) |
| llama_evidence_rle_reduce_gemini       | llama3.2 1b     | mask → filter → rle + priority appendix | gemini |         6 | Llama produced empty evidence; reduce output “no data”               |
| llama_evidence_warnerr_appendix_gemini | llama3.2 1b     | filter → warn_err + priority appendix   | gemini |         4 | Missed most of golden reference; placeholder-ish evidence            |

### v0.5 conclusion

- **Phi can extract a few correct facts** (high faithfulness) but drops too much, so **completeness/error_coverage collapse**.\n
- **Llama 1b is unreliable** for strict verbatim JSON extraction under CLI fallback; it sometimes outputs empty/invalid evidence.\n
- Next hypothesis (v0.6): local models should output **raw `evidence_lines[]` (verbatim only)** with forced inclusion rules: “include all `pass_rate=` lines and all `Phase/Track` lines”, then Gemini structures that list.\n

**CLI:** `uv run python scripts/run.py all_v0.5`

---

## v0.6 — Gemini-only compact payloads (cost frontier search)

**Goal:** keep ≥14/15 while slashing Gemini input tokens via deterministic payloads (Drain templates + warn/err).

### Architecture

```
cleaned_lines
  → filter_log_lines (drop tqdm/dup warnings; keep priority)
  → payload builder (one of: compact drain templates, warn_err, or hybrid)
  → gemini distill (standard LogGuard prompt)
  → gemma judge
```

### v0.6 results (2026-06-30)

| ID                              | Payload                          | Judge /15 | Distill tok | Notes                                           |
| ------------------------------- | -------------------------------- | --------: | ----------: | ----------------------------------------------- |
| **warn_err_plus_drain_top15**   | warn_err + compact drain top15   |    **14** |   **4,721** | New best cost/quality point (≥14 at <5k tokens) |
| drain_compact_top30_manifest30  | compact drain top30 + manifest30 |        13 |       4,189 | Good but missing some comparative context       |
| drain_compact_top20_with_sample | compact drain top20 + 1 sample   |        10 |       3,137 | Too lossy                                       |
| drain_compact_top20             | compact drain top20              |         9 |       2,235 | Too lossy                                       |
| drain_compact_top30             | compact drain top30              |         9 |       2,361 | Too lossy                                       |
| warn_err_manifest30             | warn_err                         |         9 |       3,906 | Too lossy                                       |

### v0.6 conclusion

- Pure compact Drain payloads are **too lossy** (9–10/15) despite being very cheap.\n
- The hybrid **warn_err + a small template list** is the sweet spot: **14/15 at ~4.7k tokens**, beating v0.2 `drain_filtered_masks` (~5.8k) and massively beating full filtered text.\n

**CLI:** `uv run python scripts/run.py all_v0.6`

---

## v0.7 — Headroom + output constraining (tools)

### Headroom integration

Integrated `headroom-ai` as an optional stage:

- `src/log_guard/preprocess/headroom_compress.py`
- pipeline stage name: `headroom` (in `src/log_guard/preprocess/pipeline.py`)

Current usage compresses a single payload message via `headroom.compress([{role: user, content: payload}])`.

### v0.7 results (2026-06-30)

| ID                                            | Payload tweak                             | Distill tok | Judge /15 | Notes                                                                                |
| --------------------------------------------- | ----------------------------------------- | ----------: | --------: | ------------------------------------------------------------------------------------ |
| **warn_err_plus_drain_top15_headroom**        | headroom on v0.6 hybrid                   |   **4,682** |    **14** | Headroom produced no meaningful size reduction on this payload (ratio ~1.0)          |
| mask_rle_headroom                             | headroom on compact RLE payload           |       2,412 |        10 | Too lossy                                                                            |
| warn_err_plus_drain_top15_manifest30_priority | + manifest30 + priority appendix          |      10,308 |        13 | Error coverage improved, but higher tokens and slightly worse faithfulness/concision |
| warn_err_plus_drain_top18_manifest30          | + manifest30 + bigger template list       |       6,334 |         9 | Adding manifest hurt judge (noise/less signal density)                               |
| warn_err_plus_drain_top12_manifest30          | + manifest30 + smaller template list      |       5,969 |         7 | Too lossy + manifest didn’t help                                                     |
| warn_err_plus_drain_top15_priority_samples    | add samples only for “priority” templates |       4,905 |         9 | Sample context didn’t improve; judge still found gaps                                |

### v0.7 takeaway

1. **Headroom plumbing works**, but on this dataset/payload it didn’t shrink tokens.
2. **Naively adding a “manifest” prefix hurts** (lower judge scores) — it introduces extra lines that don’t translate into higher completeness for this golden reference.
3. **Priority appendix helps coverage but blows tokens**; net score stays ≤13.
4. The cost frontier still remains **`warn_err_plus_drain_top15` (v0.6)** and **`warn_err_plus_drain_top15_headroom` (v0.7)**: **14/15 at ~4.7k tokens**.

**CLI:** `uv run python scripts/run.py all_v0.7`

---

## v0.8 — Output constraining + semantic centroids + signature-only payloads

**Goal:** test the ideas that were missing in v0.7:

- **Output constraining**: force Gemini to output fewer lines / bullets.
- **Signature-only payloads**: strip timestamps/loguru scaffolding to reduce token waste.
- **Semantic clustering + centroid selection**: pick diverse “representative” evidence lines instead of sending the full stream.

### Architecture

New pipeline stages:

- `signature_only` (`src/log_guard/preprocess/signature_only.py`): `INFO module:fn:line - msg` → `INFO module:fn:line — msg`
- `semantic_centroids` (`src/log_guard/preprocess/semantic_cluster.py`): TF‑IDF → KMeans → pick centroid-nearest lines per cluster

New prompt variant:

- `distiller_ultra_compact` (`prompts.py`, `prompt_key="ultra"`): cap output to **≤12 total one-line bullets**

### v0.8 results (2026-06-30)

| ID                                | Stages                                       | Distill tok | Judge /15 | Notes                                                                     |
| --------------------------------- | -------------------------------------------- | ----------: | --------: | ------------------------------------------------------------------------- |
| sig_only_rle_ultra                | filter → signature_only → rle                |      12,684 |        10 | Output was compact but judge flagged missing coverage/faithfulness issues |
| semantic_centroids_ultra          | filter → semantic_centroids                  |       2,987 |         8 | Very cheap but incomplete (centroids drop critical metrics/events)        |
| sig_only_semantic_centroids_ultra | filter → signature_only → semantic_centroids |       2,758 |         9 | Signature helps faithfulness, but completeness still collapses            |

### v0.8 takeaway

1. **Pure output constraining is not free**: it reduces output tokens, but can lower judge completeness/error coverage.
2. **Centroid-only selection is too lossy** at current settings (40 clusters × 2 lines): it misses key “pass_rate/track” lines.
3. Next iteration should combine centroids with a **deterministic priority injector** (always include all `pass_rate` / phase / error signature lines) before distillation.

**CLI:** `uv run python scripts/run.py all_v0.8`

---

## v0.9 — Fixed funnel order + traceback context + YAML output schema

**Goal:** address the three insufficiencies from analysis: broken stage order, traceback gap, and conversational output.

### Architecture

Strict normalization funnel (order matters):

```
filter → signature_only → mask → global_dedup → warn_err(normalize) → drain_top15 → gemini
```

Code changes:

- `warn_err.py`: signature-based dedup keys; phase/track lines no longer tagged as `ERR`; optional traceback ±N context
- `dedup.py`: `global_dedup_lines` with protected lines (`pass_rate=`, experiment boundaries)
- `compression_v06.py`: `preprocess_stages` funnel + `prompt_key` support
- `prompts.py`: `distiller_yaml` strict schema (format constraint, not volume constraint)

### v0.9 results (2026-06-30)

| ID                            | Funnel                | Prompt   | Distill in tok | Judge /15 | Notes                                                                      |
| ----------------------------- | --------------------- | -------- | -------------: | --------: | -------------------------------------------------------------------------- |
| **funnel_warnerr_drain**      | sig→mask→global_dedup | markdown |      **2,248** |    **14** | Payload 5.5k chars (was 8.4k); global_dedup dropped 271 lines              |
| funnel_warnerr_drain_yaml     | sig→mask→global_dedup | yaml     |          2,236 |        10 | Output cheaper (392 out tok) but `takeaway` field caused wrong comparisons |
| funnel_traceback_yaml         | + traceback_context=5 | yaml     |          2,236 |        10 | No real tracebacks in eval log; no benefit                                 |
| funnel_sig_mask_warnerr_drain | sig→mask only         | markdown |          2,373 |         8 | Without global_dedup, still too noisy                                      |

### v0.9 takeaway

1. **Your funnel diagnosis was correct.** `signature_only → mask → dedup → warn_err` cut payload ~34% and held **14/15** at **~2.2k input tokens** (best cost point so far).
2. **global_dedup must protect `pass_rate=` lines** — an early run dropped `pass_rate=0.260` because Jaccard matched `0.310` lines; fixed with protected-line exemptions.
3. **YAML schema helps output tokens, not faithfulness** — constraining _format_ works; asking for a `takeaway` field caused Gemini to compare smoke-test 0.500 vs full-eval 0.310 incorrectly.
4. **Remaining gap to 15/15 is deterministic metric binding** — pass rates must be pre-associated with experiment IDs + sample counts (`Saved 10` vs `Saved 300`) in the payload; Gemini cannot reliably infer this from chronology alone.

**CLI:** `uv run python scripts/run.py all_v0.9`

---

## v0.10 — Facts binding, Headroom layering, concise output, payload variants

**Goal:** bind metrics deterministically, exploit Headroom CCR compression, test output-format constraints and payload token hacks.

### Headroom (CCR) — how it works here

Headroom is **lossy on the wire, lossless end-to-end** via Compress-Cache-Retrieve (CCR):

1. **OffloadTransforms** drop repetitive/bloaty bytes and stash originals in a cache keyed by hash.
2. **`<ccr:HASH>` markers** replace offloaded spans in the prompt sent to the LLM.
3. **ReformatTransforms** (e.g. LogTemplate/JsonMinifier) losslessly densify structure first.
4. On this project we call `headroom.compress(..., savings_profile="agent-90")` which achieved **~29% shrink** on v0.9-sized payloads (5504 → 3911 chars). Raw unprocessed Kaggle logs did **not** compress (ratio 1.0) — Headroom needs semi-structured/log-like input.

### v0.10 architectures

| ID                         | Pipeline                                                   | Prompt                             |
| -------------------------- | ---------------------------------------------------------- | ---------------------------------- |
| facts_funnel_concise       | v0.9 funnel + bound facts YAML prefix + drain              | concise_formal (no takeaway/purge) |
| facts_funnel_no_drain      | funnel + facts, warn_err only                              | facts_polish                       |
| headroom_first_facts_layer | funnel → Headroom → facts + warn_err layer                 | facts_polish                       |
| headroom_payload_facts     | funnel payload → Headroom → facts prepended (uncompressed) | facts_polish                       |
| funnel_ref_index           | numbered INDEX + keyword HINTS                             | ref_index (verbatim copy)          |
| funnel_strip_punct         | funnel + strip punctuation/spaces                          | minimal                            |
| funnel_word_vocab          | funnel + top-15 long-token 2-char codes                    | minimal                            |
| facts_polish_minimal       | facts + no drain + minimal prompt                          | minimal                            |

### v0.10 results (2026-06-30)

| ID                         | Judge /15 | Distill in tok | Distill out tok | Notes                                                         |
| -------------------------- | --------: | -------------: | --------------: | ------------------------------------------------------------- |
| **facts_funnel_concise**   |    **14** |          3,059 |             485 | **faithfulness 3/3, error_coverage 3/3** — best v0.10         |
| headroom_payload_facts     |        13 |          2,337 |             359 | Cheapest tokens; some faithfulness drift from compressed body |
| facts_funnel_no_drain      |        13 |          2,451 |             428 | Removing drain OK; loses chronology context                   |
| facts_polish_minimal       |        12 |              — |               — | Minimal prompt still verbose output                           |
| funnel_ref_index           |        10 |              — |               — | INDEX too large (18k chars); copy mode costly                 |
| funnel_word_vocab          |        10 |              — |               — | VOCAB encoding confused model                                 |
| funnel_strip_punct         |         9 |  4,228 payload |               — | Aggressive strip hurts readability                            |
| headroom_first_facts_layer |        10 |    22k payload |               — | Headroom-first on line stream + layer = bloated               |

### v0.10 takeaway

1. **Bound facts + concise markdown** fixes the ERR-tag faithfulness bug and hits **14/15 with 3/3 on faithfulness + error_coverage**.
2. **Headroom post-payload** (`headroom_payload_facts`) is viable for token savings when facts block is layered **after** compression.
3. **Headroom-first on raw line streams** does not help (payload ballooned to 22k).
4. **Removing drain** is safe for metrics but costs completeness (no experiment chronology).
5. **Strip-punct / word-vocab / ref-index** are too aggressive or too large for this eval log — deprioritize.
6. Remaining gap to 15/15: deterministic **syntax error counts** + explicit **repair_min truncated** flag in facts block.

**CLI:** `uv run python scripts/run.py all_v0.10`

---

## multi_eval — Cross-log validation (eval 2, 8, 9, 10)

**Goal:** Re-run the 12 strongest / near-miss pipelines from v0.2–v0.10 on four gold logs instead of only `10.txt`. Same judge (Gemma-4-31b-it) and criteria; `metrics.json` stores per-eval breakdown under `evals` and averaged scores in top-level `phases`.

**Eval suite:** `data/eval_1/raw/{2,8,9,10}.txt` vs matching gold.

### multi_eval results (2026-07-01)

| ID                        |   Avg /15 | eval 2 | eval 8 | eval 9 | eval 10 | Avg distill in | Avg distill out | Notes                                    |
| ------------------------- | --------: | -----: | -----: | -----: | ------: | -------------: | --------------: | ---------------------------------------- |
| **baseline_filtered**     | **14.75** |     15 |     14 |     15 |      15 |         19,056 |             746 | Still ceiling on 3/4 logs                |
| **baseline_gemini**       | **14.75** |     15 |     15 |     15 |      14 |         55,714 |             788 | Full-context reference                   |
| **mask_rle_gemini**       | **14.25** |     14 |     14 |     15 |      14 |         12,837 |             759 | RLE holds on diverse logs                |
| **compact_prompt_gemini** | **13.75** |     14 |     13 |     14 |      14 |         18,785 |             638 | Prompt-only variant generalizes          |
| **facts_funnel_concise**  |  **14.0** |     14 |     14 |     14 |      14 |          3,036 |             400 | Stable 14/15 on all four                 |
| headroom_payload_facts    |      13.5 |     14 |     14 |     13 |      13 |          2,189 |             336 | Cheapest strong run                      |
| facts_funnel_no_drain     |      13.5 |     14 |     13 |     14 |      13 |          2,402 |             336 | No drain OK cross-log                    |
| warn_err_plus_drain_top15 |      13.0 |     14 |     11 |     13 |      14 |          4,342 |             766 | Weak on eval 8                           |
| funnel_warnerr_drain      |      12.0 |     14 |     13 |     12 |   **9** |          2,350 |             632 | **Regresses on 10.txt** vs single-log 14 |
| warn_err_only_gemini      |      11.5 |     13 |      9 |     10 |      14 |          3,691 |             722 | Ultra-cheap fails eval 8/9               |
| drain_filtered_masks      |      11.5 |     11 |     13 |     11 |      11 |          5,914 |             728 | v0.2 classic does not generalize         |
| drain_filtered_lowsim     |     10.25 |     10 |     10 |     11 |      10 |          6,946 |             788 | Worst generalizer                        |

### multi_eval takeaway

1. **Quality ceiling is real:** `baseline_filtered` and `baseline_gemini` tie at **14.75 avg** — compression pipelines can match but not beat full/filtered context on hard logs.
2. **facts_funnel_concise is the most consistent compressor:** flat **14/15 on all four logs** (vs 14 on 10.txt alone) — best trade-off for production.
3. **Single-log winners can regress:** `funnel_warnerr_drain` dropped to **9 on eval 10** (was 14 on 10.txt only) — funnel fixes are log-shape sensitive.
4. **Drain-heavy v0.2 pipelines underperform cross-log:** `drain_filtered_masks` and `drain_filtered_lowsim` avg **~11** — template selection does not transfer.
5. **Per-eval scores live in `metrics.json`:** `phases.judge.overall_scores_by_eval`, `criteria.*.scores_by_eval`, and `evals/{id}/` artifact copies.
6. **Dataset tag:** top-level `dataset` in `metrics.json` — suite name for aggregate runs (`kaggle_ml`), or `{suite}/{eval_id}` for subruns (`kaggle_ml/2`). Backfill old runs: `uv run python scripts/backfill_metrics_dataset.py`.

**CLI:** `uv run python scripts/run.py all_multi_eval` (Kaggle suite)  
**Results layout:** `results/multi_eval/{suite_name}/{experiment}/{timestamp}/`

- `kaggle_ml` — eval logs 2, 8, 9, 10 (with gold, judged)
- `loghub_sample` — apache, linux, healthapp, zookeeper, proxifier (with gold, judged)

**LogHub batch:** `uv run python scripts/run.py all_multi_eval_loghub`  
**Leaderboard:** `uv run python analysis/leaderboard.py --topic multi_eval/kaggle_ml --no-plots`

### loghub_sample results (2026-07-01)

Eval: apache, linux, healthapp, zookeeper, proxifier (2000-line LogHub samples + gold).

| ID                     |  Avg /15 | apache | linux | healthapp | zookeeper | proxifier | Avg distill in | Notes                    |
| ---------------------- | -------: | -----: | ----: | --------: | --------: | --------: | -------------: | ------------------------ |
| **mask_rle_gemini**    | **14.6** |     15 |    14 |        14 |        15 |        15 |         75,424 | Best on real-world logs  |
| baseline_filtered      |     13.6 |     14 |    14 |        14 |        15 |        11 |        105,661 | High token cost          |
| drain_filtered_masks   |     13.2 |     13 |    15 |        13 |        14 |        11 |          5,948 | Cheap + strong           |
| funnel_warnerr_drain   |     10.4 |      8 |    10 |         9 |        14 |        11 |          5,037 | Funnel OK on ZK only     |
| facts_funnel_concise   |      7.8 |      8 |    10 |         6 |        10 |         5 |          4,894 | Kaggle facts block hurts |
| headroom_payload_facts |      7.4 |      9 |     9 |         7 |         9 |         3 |            784 | Headroom + facts overfit |
| warn_err_only_gemini   |      7.2 |      5 |     9 |         9 |        13 |         0 |         23,474 | Proxifier collapse       |

**LogHub takeaway:** Pipelines tuned on Kaggle ML logs (`facts_*`, `headroom_*`, `warn_err_only`) **do not transfer** to LogHub. Generic **filter + RLE** (`mask_rle_gemini`) wins; **drain_filtered_masks** is the best cost/quality compromise.

---

## v0.11 — Headroom LogCompressor probe + Whisperer on linux

**Problem:** Prior `headroom.compress()` integration returned `router:noop` on log files — `compress_user_messages` alone is insufficient; ContentRouter classifies Kaggle/syslog as PLAIN_TEXT and Kompress often declines. Headroom's **LogCompressor** (deterministic, Concept A) works directly: 83k→5k chars on `10.txt`, 199k→13k on `linux.txt`.

**New pipeline:** `headroom_log_baseline_gemini` = raw log → `LogCompressor` → Gemini distill → judge.

### headroom_probe results (eval 10 + linux)

| ID                           |  Avg /15 | eval 10 | linux | Avg distill in tok | Headroom chars    |
| ---------------------------- | -------: | ------: | ----: | -----------------: | ----------------- |
| baseline_gemini              | **12.0** |      13 |    11 |             77,824 | —                 |
| headroom_log_baseline_gemini |     10.5 |      11 |    10 |          **6,198** | 83k→5k / 199k→13k |

**Takeaway:** LogCompressor cuts tokens ~**92%** but judge score drops **~1.5 pts** vs full-context baseline — aggressive line selection loses context Gemini needs for completeness/faithfulness.

### whisperer_linux (eval linux only)

| ID                       |    Score | Notes                                                                         |
| ------------------------ | -------: | ----------------------------------------------------------------------------- |
| logwhisperer_phi_distill | **1/15** | phi3:3.8b via Ollama on 1999 filtered lines (~15 min); hallucinated structure |

**CLI:** `uv run python scripts/run.py all_headroom_probe` · `all_whisperer_linux`  
**Results:** `results/multi_eval/headroom_probe/` · `whisperer_linux/`

### v0.11 LogHub long-tail drain fix (2026-07-01)

**Problem:** Top-N Drain frequency trap on system logs — rare anomalies (auth failures, port scans) dropped while repetitive INFO lines dominate.

**Fixes:** `drain_tail_n` (rare clusters + raw samples), broader warn_err heuristics, `warn_err_context_window` ±3.

| ID                          |  Avg /15 | apache | linux | healthapp | zookeeper | proxifier | Notes                         |
| --------------------------- | -------: | -----: | ----: | --------: | --------: | --------: | ----------------------------- |
| loghub_funnel_longtail      |     12.0 |     11 |    12 |        11 |        14 |        12 | Top-10 + tail-10 drain        |
| loghub_funnel_longtail_ctx3 | **12.2** |     11 |    13 |        12 |        15 |        10 | + ±3 context around anomalies |
| funnel_warnerr_drain (v0.9) |     10.4 |      8 |    10 |         9 |        14 |        11 | Baseline without long-tail    |

**CLI:** `uv run python scripts/run.py loghub_funnel_longtail_ctx3` · included in loghub multi-eval batches

---

## v0.12 — Chronological inline Drain + count dedup + temporal strip

**Goal:** Fix LogHub chronological blindness and Kaggle metric binding via isolated pipeline deltas. Each experiment changes one axis vs `v012_control` (longtail funnel baseline).

### New preprocess stages

| Stage                | Module                  | What it does                                                               |
| -------------------- | ----------------------- | -------------------------------------------------------------------------- |
| `temporal_strip`     | `temporal_strip.py`     | Strip syslog/apache/kaggle prefixes; normalize hex/PIDs before clustering  |
| `dedup_counts`       | `dedup_counts.py`       | Global fuzzy dedup with `(×N)` counts instead of deletion                  |
| `traceback_preserve` | `traceback_preserve.py` | Full `[TRACEBACK]` blocks + optional ±N context (not TRACE graph collapse) |
| `inline_drain`       | `inline_drain.py`       | Chronological `[×N] <DRAIN:id> template` timeline + rare-cluster samples   |

**New prompt:** `distiller_chrono_steps` (`prompt_key: chrono`) — numbered chronological steps, no takeaway/purge.

### v0.12 experiments (isolated deltas)

| ID                         | Delta isolated                | Pipeline summary                                                        |
| -------------------------- | ----------------------------- | ----------------------------------------------------------------------- |
| `v012_control`             | Baseline                      | sig→mask→global_dedup + warn_err + top-10/tail-10 drain                 |
| `v012_chrono_prompt`       | Chrono distiller prompt only  | control + `prompt_key: chrono`                                          |
| `v012_chrono_dedup_counts` | Temporal strip + dedup counts | temporal→sig→mask→dedup_counts + chrono prompt                          |
| `v012_chrono_inline_drain` | Inline chronological Drain    | control funnel + inline timeline payload + chrono prompt                |
| `v012_traceback_preserve`  | Full traceback blocks         | traceback_preserve→sig→mask→dedup + control payload                     |
| `v012_chrono_full`         | All of the above              | temporal + traceback + dedup_counts + inline drain + anomaly-first scan |

### v0.12 multi_eval — kaggle_ml (eval 2, 8, 9, 10)

| ID                       |   Avg /15 | eval 2 | eval 8 | eval 9 | eval 10 | Avg distill in | Notes                              |
| ------------------------ | --------: | -----: | -----: | -----: | ------: | -------------: | ---------------------------------- |
| **v012_chrono_full**     | **14.25** |     15 |     15 |     14 |      13 |         23,016 | Best v0.12; near ceiling           |
| v012_chrono_inline_drain |      13.0 |     14 |     15 |     14 |   **9** |         17,773 | Strong except eval 10 regression   |
| v012_chrono_prompt       |      12.5 |     14 |     11 |     13 |      12 |          3,376 | Prompt-only delta modest           |
| v012_traceback_preserve  |      12.5 |     14 |     12 |     14 |      10 |          3,467 | Neutral on Kaggle (few tracebacks) |
| v012_control             |     12.25 |     13 |     13 |     13 |      10 |          3,467 | Same funnel as v0.11 longtail      |
| v012_chrono_dedup_counts |      11.5 |     12 |     10 |     12 |      12 |          3,523 | Temporal+counts hurt eval 8        |

### v0.12 multi_eval — loghub_sample (apache, linux, healthapp, zookeeper, proxifier)

| ID                       |  Avg /15 | apache | linux | healthapp | zookeeper | proxifier | Avg distill in | Notes                               |
| ------------------------ | -------: | -----: | ----: | --------: | --------: | --------: | -------------: | ----------------------------------- |
| **v012_chrono_full**     | **13.4** |     14 |    13 |        15 |        15 |        10 |        117,013 | Best LogHub v0.12; beats v0.11 12.2 |
| v012_chrono_inline_drain |     12.4 |      8 |    14 |        14 |        15 |        11 |         79,916 | Best single delta (+0.6 vs control) |
| v012_control             |     11.8 |     10 |    13 |        10 |        15 |        11 |         15,048 | Longtail funnel baseline            |
| v012_traceback_preserve  |     11.4 |     10 |    11 |        11 |        14 |        11 |         15,048 | Neutral                             |
| v012_chrono_prompt       |     10.6 |     11 |    11 |        10 |        14 |     **7** |         14,957 | Prompt hurts proxifier              |
| v012_chrono_dedup_counts |      9.4 |     12 | **7** |        10 |         9 |         9 |          9,349 | Over-collapses rare system signals  |

### v0.12 takeaway

1. **`v012_chrono_full` is the new cross-domain winner:** 14.25 Kaggle / 13.4 LogHub — inline chronology + anomaly context fixes LogHub without sacrificing Kaggle.
2. **Inline drain alone** is the highest-leverage single change on LogHub (+0.6); on Kaggle it regresses eval 10 (9/15) due to payload verbosity without facts binding.
3. **Dedup counts + temporal strip** over-compress LogHub rare events (−2.4 vs control) — keep for Kaggle experiments, disable on system logs.
4. **Chrono prompt without payload changes** regresses LogHub proxifier (7/15) — prompt shape depends on inline timeline being present.
5. **`v012_chrono_full` payloads are large** (~20–117k distill tokens) — quality gain is real; next iteration should cap inline timeline length while keeping anomaly + long-tail appendix.

**CLI:** `uv run python -m log_guard.cli all_v0.12` · `all_multi_eval_v012` · `all_multi_eval_v012_loghub`  
**Results:** `results/multi_eval/{kaggle_ml,loghub_sample}/v012_*/` + subrun copies under `results/v0.12/`

---

## v0.15 — Generic value extraction + hash reattachment

**Goal:** Separate bulky log _values_ from distillation narrative. Extract deterministically (kv, dict, tensor, entropy), hash/replace in-place without reordering, distill on clean payload, then reattach hashes via isolated paste strategies. Eval probe: `10.txt` + `linux.txt` only.

### New preprocess stages

| Stage           | Module             | What it does                                                                |
| --------------- | ------------------ | --------------------------------------------------------------------------- |
| `value_extract` | `value_extract.py` | Regex/stack extractors; whole-line `[HASH_*]` replace; sidecar appendix     |
| `value_paste`   | `value_paste.py`   | Post-distill: OOB appendix, line-anchor inject, fuzzy two-pointer alignment |

**Default prompt:** `distiller_stream` (`prompt_key: stream`) — pure chronological telegraphic compression.

**Control:** temporal strip + clean lines (same baseline as v0.14 control, but stream prompt).

### Extraction methods (isolated per experiment)

| Method  | Trigger heuristic                                 | Replacement                           |
| ------- | ------------------------------------------------- | ------------------------------------- |
| kv      | ≥2 metric-like `key=value` pairs (skips pip/`==`) | Scrub values → hash line if ≥80 chars |
| dict    | Balanced `{...}` blocks ≥20 chars                 | `[DICT_EXTRACTED]` stub → hash line   |
| tensor  | `tensor(` / `array(` / torch/np prefixes          | `[Matrix: shape=…, dtype=…]` metadata |
| entropy | tokens ≥30 chars, Shannon entropy ≥4.5            | `[ENTROPY:HASH]` per token            |

### Hash placement strategies

| Strategy    | `hash_mode` | Post-distill                            | Reducer sees hashes?  |
| ----------- | ----------- | --------------------------------------- | --------------------- |
| inplace     | inplace     | none                                    | yes (`[HASH_*]`)      |
| oob         | strip       | `[AVAILABLE CONTEXT HASHES]` appendix   | no                    |
| line_anchor | strip       | inject at `[Lines X-Y]` or OOB fallback | no (numbered payload) |
| pointer     | pointer     | none (+ preserve prompt)                | yes (explicit)        |
| fuzzy       | strip       | two-pointer sentence↔line alignment     | no                    |
| keep_params | inplace     | none + `keep_rare` + `keep_ml_keywords` | partial               |

### v0.15 experiments

| ID                      | Isolated delta                                     |
| ----------------------- | -------------------------------------------------- |
| `drain_v15_control`     | Baseline (no extraction)                           |
| `drain_v15_kv`          | kv extractor only                                  |
| `drain_v15_dict`        | dict/JSON block extractor only                     |
| `drain_v15_tensor`      | tensor/array scrub only                            |
| `drain_v15_entropy`     | entropy token scrub only                           |
| `drain_v15_all_inplace` | all extractors, inplace hashes                     |
| `drain_v15_oob`         | all extractors, strip + OOB appendix after distill |
| `drain_v15_keep_params` | all extractors + preserve rare/ML-keyword lines    |
| `drain_v15_line_anchor` | strip + numbered payload + line-anchor paste       |
| `drain_v15_pointer`     | all extractors, pointer preservation prompt        |
| `drain_v15_fuzzy`       | strip + fuzzy two-pointer paste                    |

### v0.15 probe results (10.txt / linux.txt)

| ID                    | 10 /15 | linux /15 | payload 10 | lines hashed (10) | distill out 10 | Notes                                    |
| --------------------- | -----: | --------: | ---------: | ----------------: | -------------: | ---------------------------------------- |
| **drain_v15_dict**    | **13** |         0 |     69,470 |                 9 |            955 | Best on 10; dict blocks only             |
| **drain_v15_fuzzy**   | **13** |         0 |     69,382 |                27 |          1,411 | All extractors + fuzzy paste             |
| drain_v15_line_anchor |     12 |         0 |     79,588 |                27 |          2,690 | Numbered payload + line-anchor           |
| drain_v15_kv          |     10 |         0 |     71,355 |                12 |          1,480 | kv-only delta                            |
| drain_v15_entropy     |     10 |         0 |     71,313 |                 6 |          1,185 | entropy-only delta                       |
| drain_v15_control     |      9 |         0 |     71,995 |                 0 |          1,405 | stream prompt baseline                   |
| drain_v15_keep_params |      9 |         0 |     71,157 |                11 |          2,222 | rare + ML keyword preserve               |
| drain_v15_pointer     |      9 |         0 |     68,148 |                27 |          1,735 | explicit hash preservation prompt        |
| drain_v15_tensor      |      8 |     **1** |     71,995 |                 0 |          1,092 | no tensors in probe logs                 |
| drain_v15_all_inplace |      7 |         0 |     68,148 |                27 |          1,286 | combined in-place hashes                 |
| drain_v15_oob         |      7 |         0 |     69,382 |                27 |          3,498 | OOB appendix bloats judge input on linux |

**Early takeaway:** dict-only extraction and fuzzy post-paste beat the stream control on 10 (13 vs 9). Linux remains near-zero across all variants (395 lines hashed there — appendix/OOB strategies explode distill output). Lark parser deferred (no dependency); regex/stack heuristics used instead.

**CLI:** `uv run python -m log_guard.cli all_v0.15_probe` · `temp/summarize_v015.py`  
**Results:** `results/v0.15/drain_v15_*/`

---

## v0.16 — Character-level cleaning tracks

**Goal:** Reduce token waste from invisible/noisy characters (ANSI, control codes, progress bars, numeric arrays, whitespace) without lowercasing. Optional dict value extraction (v0.15 best) layered on top. Eval probe: `10.txt` + `linux.txt`.

### New preprocess stage

| Stage        | Module          | What it does                                                                                                           |
| ------------ | --------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `char_clean` | `char_clean.py` | ANSI/control annihilation, `\r` collapse, progress→`[PROGRESS]`, float-array mask, ws→tab, optional special-char strip |

**Pipeline order:** char_clean (pre) → temporal_strip → value_extract → char_clean (post: ws/special only). **Never lowercases** output text.

### v0.16 experiment tracks

| ID                          | Track                                                 |
| --------------------------- | ----------------------------------------------------- |
| `drain_v16_control`         | Pure log (`clean_line` only — no char_clean/temporal) |
| `drain_v16_simple`          | ANSI + progress + arrays + ws→tab                     |
| `drain_v16_full`            | simple + temporal strip                               |
| `drain_v16_special`         | full + special-char strip (`[]{}^` etc.)              |
| `drain_v16_extract_dict`    | dict extract + simple clean                           |
| `drain_v16_extract_full`    | dict extract + full clean                             |
| `drain_v16_extract_special` | dict extract + special strip                          |

**CLI:** `uv run python -m log_guard.cli all_v0.16_probe` · `temp/summarize_v016.py`  
**Results:** `results/v0.16/drain_v16_*/`

---

## v0.13 in-place fixes (DRAIN RLE structural tax)

**Problems fixed:**

- `[×1] <DRAIN:id>` prefix on every unique line inflated payloads (structural tax).
- Sequence collapse fell back to `[×1]` on non-matching patterns.
- DRAIN defaults were too strict (`sim_th=0.4`) with minimal masks.

**Fixes (apply to all `drain_rle_*` configs):**

- **Frequent-only RLE:** consecutive `run > 1` → `[×N] <DRAIN:id> tpl`; singles → raw line verbatim.
- **Soft DRAIN defaults:** `sim_th=0.20`, `depth=3`, `max_children=10`, full lexical masks on.
- **New threshold sweeps:** `drain_rle_jaccard_low` (0.65), `drain_rle_jaccard_vlow` (0.50), `drain_rle_semantic_low/vlow`.

Re-run: `uv run python -m log_guard.cli all_v0.13_probe`

### v0.13 probe results after fix (10.txt / linux.txt)

| ID                      | 10 /15 | linux /15 | payload 10 | rle_merged | Notes                      |
| ----------------------- | -----: | --------: | ---------: | ---------: | -------------------------- |
| **drain_rle_sequence**  | **15** |         0 |     37,375 |        607 | Best on 10                 |
| drain_control_clean     |     14 |         6 |     71,995 |          — | Baseline                   |
| drain_rle_jaccard_low   |     14 |         6 |     31,879 |        661 | Jaccard 0.65               |
| drain_rle_semantic_tpl  |     14 |         6 |     31,943 |        657 | TF-IDF 0.85                |
| drain_rle_semantic_low  |     14 |         6 |     31,024 |        676 | TF-IDF 0.65                |
| drain_rle_semantic_vlow |     14 |         0 |     30,637 |        687 | TF-IDF 0.50                |
| drain_rle_nostrip       |     13 |         6 |     36,051 |        655 | No temporal strip          |
| drain_rle_jaccard_tpl   |     13 |         6 |     31,959 |        656 | Jaccard 0.85               |
| drain_rle               |     11 |         0 |     32,171 |        654 | Soft DRAIN + freq-only RLE |
| drain_rle_jaccard_vlow  |     11 |         6 |     31,029 |        678 | Jaccard 0.50               |

**Takeaway:** Frequent-only RLE cut payload ~72k → ~32k on 10 with no `[×1]` tax. `drain_rle_sequence` hits 15/15 on 10. Linux improved to 6/15 on several variants (was ~0–6 pre-fix).

---

## v0.17 — Full lexical masking + ghost projection + Lark sieve

**Goal:** Domain lexical masks before DRAIN; ghost two-pass keeps raw narrative; Lark dict `<MASK>` before ghost.

| ID                            | Pipeline                                  |
| ----------------------------- | ----------------------------------------- |
| `drain_v17_control`           | temporal strip + clean lines              |
| `drain_v17_aggressive_clean`  | lexical mask → soft DRAIN → freq-only RLE |
| `drain_v17_ghost_projection`  | cluster on masked copy, RLE on originals  |
| `drain_v17_lark_ghost`        | Lark dict `<MASK>` → ghost projection     |
| `drain_v17_jaccard_low/vlow`  | aggressive clean + lower Jaccard merge    |
| `drain_v17_semantic_low/vlow` | aggressive clean + lower TF-IDF merge     |

### v0.17 probe results (10.txt / linux.txt)

| ID                         | 10 /15 | linux /15 | payload 10 | Notes                               |
| -------------------------- | -----: | --------: | ---------: | ----------------------------------- |
| **drain_v17_lark_ghost**   | **13** |         0 |     28,828 | Best on 10 — Lark `<MASK>` + ghost  |
| drain_v17_ghost_projection |     12 |     **1** |     31,492 | Best linux; raw narrative preserved |
| drain_v17_control          |     11 |         0 |     71,995 | Stream baseline                     |
| drain_v17_jaccard_low      |      9 |         0 |     28,010 | Lower Jaccard modest                |
| drain_v17_aggressive_clean |      8 |         0 |     28,342 | Masked payload to DRAIN             |
| drain_v17_semantic_low     |      8 |         0 |     28,091 | TF-IDF 0.65                         |
| drain_v17_jaccard_vlow     |      7 |         0 |     27,175 | Aggressive merge regresses          |
| drain_v17_semantic_vlow    |      7 |         0 |     27,456 | TF-IDF 0.50 regresses               |

Payload compression on 10: ~72k → ~28k (≈60% reduction). Ghost/lark beat aggressive_clean on judge score.

**CLI:** `uv run python -m log_guard.cli all_v0.17_probe` · `temp/summarize_v017.py`  
**Results:** `results/v0.17/drain_v17_*/`

---

## Cross-version ranking (best run per pipeline)

| Rank | Topic | Pipeline             |     Score | Distill tok | Dataset       |
| ---: | ----- | -------------------- | --------: | ----------: | ------------- |
|    1 | v0.2  | baseline_filtered    |    **15** |      18,170 | 10 (single)   |
|    2 | multi | baseline_filtered    | **14.75** |      19,056 | kaggle_ml     |
|    3 | v0.12 | v012_chrono_full     | **14.25** |      23,016 | kaggle_ml     |
|    4 | v0.4  | mask_rle_gemini      |        14 |      14,990 | 10 (single)   |
|    5 | multi | facts_funnel_concise |  **14.0** |       3,036 | kaggle_ml     |
|    6 | v0.12 | v012_chrono_full     |  **13.4** |     117,013 | loghub_sample |
|    7 | v0.2  | drain_filtered_masks |        14 |       5,824 | 10 (single)   |
|    8 | v0.4  | warn_err_only_gemini |        12 |       3,947 | 10 (single)   |

**Next step (v0.5):** Combine v0.2 drain template payload (5.8k tokens, 14/15) with v0.4 RLE on remaining filtered lines; or hybrid `warn_err` + full filter appendix for metrics-only ultra-cheap mode.

---


---

## v0.18 — Value Extraction and Paste Strategies (Latest: 20260703T214606Z | Dataset: kaggle_ml/10)
Focuses on Lark grammars, block merging, and line-anchor injection.

**Control Experiment (`values_v18_control`):**
Fully Baseline. Applies ONLY `temporal_strip` and `clean_lines` (soft character cleaning). It completely disables all value extractors (Lark, Regex, Dictionary, Tensor, Entropy) and bypasses the line-anchoring / dictionary paste logic. The output is distilled using the standard distiller_stream prompt.

| ID | Score | Tokens In | Tokens Out | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `values_v18_control` | 9.5 | 65163.0 | 2362.5 | Control: temporal strip + clean lines (no extraction). |
| `values_v18_exhaustive_anchor_merge` | 10.0 | 58872.0 | 1532.5 | Exhaustive + key-stack merge 10 + block payload + ### Block N summary; Available params appended post-distill. |
| `values_v18_exhaustive_anchor_merge_instructed` | 12.0 | 58941.0 | 2068.5 | Redacted anchor + prompt note that params are pasted manually afterwards. |
| `values_v18_exhaustive_anchor_merge_instructed_more` | 10.0 | 58933.0 | 2883.0 | Redacted anchor + full redacted-log instruction (structural events only). |
| `values_v18_exhaustive_anchor_merge_line_noun` | 9.5 | 59374.0 | 1876.5 | Redacted anchor + ### Block N headings with telegraphic noun-phrase bullets. |
| `values_v18_exhaustive_anchor_merge_nokv` | 8.0 | 57422.0 | 1362.5 | Redacted anchor with lark exhaustive only (no manual KV/tensor/entropy extractors). |
| `values_v18_exhaustive_anchor_merge_noreplace` | 12.5 | 65377.0 | 2199.5 | Redacted anchor but KV-only lines stay inline; dict/json/tensor lines removed. |
| `values_v18_exhaustive_anchor_merge_redacted` | 11.5 | 56930.0 | 1419.0 | Redacted anchor: extract to DB, remove hashed lines, ### Block N summary, paste merged params. |
| `values_v18_exhaustive_line_anchor` | 12.0 | 60995.0 | 2268.0 | Exhaustive extract (lines intact) + block headers; hashes pasted post-distill. |
| `values_v18_exhaustive_ref` | 11.5 | 62024.0 | 1215.0 | Exhaustive extractors; pointers as [Ref 1], [Ref 2], … |
| `values_v18_exhaustive_total` | 12.5 | 58739.0 | 1133.5 | Lark + manual kv/tensor/entropy extractors. |
| `values_v18_exhaustive_total_brackets` | 10.5 | 58917.0 | 1699.0 | Exhaustive extractors; monotonic [#1], [#2], … pointers inline (no footer paste). |
| `values_v18_exhaustive_total_brackets_noun` | 13.0 | 62235.0 | 2154.5 | Exhaustive + [#N] inline pointers + stream_noun distiller prompt. |
| `values_v18_exhaustive_total_brackets_noun_instructed` | 13.5 | 62283.0 | 1813.5 | Brackets [#N] + stream_noun with pointer semantics instruction. |
| `values_v18_exhaustive_total_merged_brackets_noun` | 13.0 | 59312.0 | 1774.5 | Brackets [#N] + key-stack merge 10 + stream_noun prompt. |
| `values_v18_group_kv_buffer` | 11.0 | 42109.0 | 2043.5 | Exhaustive extract; stack-merge every 10 cumulative keys across hash lines into one dict. |
| `values_v18_group_kv_close` | 9.5 | 43336.5 | 843.5 | Manual KV extract only; merge consecutive KV lines before hash. |
| `values_v18_lark_basic` | 9.0 | 41846.5 | 739.5 | Lark dict-only extraction + line-anchor paste. |
| `values_v18_lark_exhaustive` | 11.0 | 40994.0 | 890.0 | Lark dict/list/tuple extraction + line-anchor paste. |
| `values_v18_line_anchor_block` | 10.5 | 48685.5 | 2364.5 | Lark dict/list/tuple + 300-line block headers (pointers on header only). |
| `values_v18_line_anchor_chars_20k` | 12.0 | 48114.5 | 2390.5 | Exhaustive line-anchor blocks split every ~20k chars (word-boundary aware). |
| `values_v18_line_anchor_concise` | 10.5 | 48412.5 | 1321.0 | Lark exhaustive + 300-line blocks + short [H#] pointers; line-anchor paste. |
| `values_v18_line_anchor_time_3000` | 10.0 | 51632.5 | 3319.5 | Exhaustive line-anchor blocks split every 3000 elapsed seconds (not fixed lines). |
| `values_v18_minimal` | 9.0 | 39800.5 | 801.5 | Exhaustive + hash stack 10 keys + short [H#id] payload; keys inlined post-distill. |
| `values_v18_replace` | 9.5 | 43326.0 | 1134.0 | Exhaustive extractors; replace entire line with pointer when extractable. |

---

## v0.19 — Stacktrace Extractions (Latest: 20260703T124906Z | Dataset: stacktraces)

**Control Experiment (`trace_v19_control`):**
Fully Baseline. Applies standard char clean and temporal strip. Stack traces are left entirely in-tact within the main payload (no hashing, no frame collapsing, no type/message extraction). Extremely token heavy. Truncates warnings to 60 chars.

| ID | Score | Tokens In | Tokens Out | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `trace_v19_close_lines` | 9.0 | 4373.0 | 462.0 | Close frame lines around crash site + type + message. |
| `trace_v19_control` | 15.0 | 30370.0 | 972.0 | Control: simple char clean + stream prompt; warnings truncated to 60 chars. |
| `trace_v19_first_last` | 13.0 | 2036.0 | 718.0 | First frame, last frame, and error message. |
| `trace_v19_frames` | 13.0 | 2828.0 | 625.0 | Frame chain (a → b → c) plus type + message per exception. |
| `trace_v19_hash_trace` | 13.0 | 2030.0 | 1017.0 | Type+message in payload; full trace hashed to extracted_values.json. |
| `trace_v19_last_only` | 10.0 | 1482.0 | 625.0 | Only the last exception in a chained traceback. |
| `trace_v19_lexical_drain` | 8.0 | 21596.0 | 581.0 | Stack lexical mask (<LNUM>/<MEM>/<DIR>) then ghost-projection DRAIN. |
| `trace_v19_rtk_hash` | 12.0 | 2030.0 | 926.0 | RTK block capture + type+message + [HASH_] pointer for full trace. |
| `trace_v19_schema_det` | 15.0 | N/A | N/A | Deterministic per-trace schema JSON; bypass distiller LLM. |
| `trace_v19_schema_gemini` | 13.0 | 30352.0 | 2443.0 | Gemini schema-only crash JSON extraction (no full trace in output). |
| `trace_v19_schema_table` | 15.0 | N/A | N/A | Deterministic Markdown table across all traces; bypass LLM. |
| `trace_v19_schema_telegraphic` | 15.0 | N/A | N/A | Deterministic telegraphic inline: [T#] Type: "msg" @ file:line (func); bypass LLM. |
| `trace_v19_schema_tuple` | 15.0 | N/A | N/A | Deterministic S-expression tuple T#(Type, msg, file:line, func); bypass LLM. |
| `trace_v19_sentry` | 12.0 | 2103.0 | 716.0 | Sentry heuristic: first frame + [... N hidden ...] + last frame + error. |
| `trace_v19_type_lexical` | 8.0 | 1482.0 | 625.0 | Type+message extraction then stack lexical masking (no DRAIN). |
| `trace_v19_type_message` | 10.0 | 1482.0 | 559.0 | Extract type + message for every exception along each trace. |
| `trace_v19_type_patterns` | 10.0 | 1091.0 | 495.0 | Basic type+message extraction + helpers/patterns.txt matchers for edge traces. |

---

## v0.20 — Prompt Engineering & Formatting (Latest: 20260703T200645Z | Dataset: kaggle_ml/10)

**Control Experiment (`output_v20_control`):**
Standard unified payload consisting of char clean, temporal strip, trace extraction, and ghost projection. The defining characteristic is its system prompt: it uses distiller_system (the legacy unstructured conversational prompt) instead of any stream, noun, or state-based constraint prompts.

| ID | Score | Tokens In | Tokens Out | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `output_v20_chrono` | 14.5 | 74813.0 | 869.5 | Uses `distiller_chrono_steps` system prompt (chronological step focus). |
| `output_v20_control` | 14.4 | 81258.86 | 796.86 | Baseline control run. Uses the default `distiller_system` prompt. |
| `output_v20_event` | 11.0 | 74748.0 | 195.5 | Uses the `distiller_event` system prompt. |
| `output_v20_event_brief` | 8.5 | 74794.0 | 276.0 | Uses the `distiller_event_brief` system prompt. |
| `output_v20_json` | 13.0 | 74799.0 | 893.0 | Uses the `distiller_json` system prompt to structure output as JSON. |
| `output_v20_minimal` | 13.5 | 74627.0 | 591.5 | Uses the `distiller_minimal` system prompt (reduced instruction set). |
| `output_v20_minimal_compact` | 15.0 | 74633.0 | 998.0 | Uses the `distiller_compact` system prompt. |
| `output_v20_stream` | 12.5 | 74771.0 | 296.5 | Uses the `distiller_stream` system prompt. |
| `output_v20_stream_noun` | 13.27 | 82391.27 | 461.67 | Uses the `distiller_stream_noun` system prompt (noun-focused state tracking). |
| `output_v20_stream_noun_block_summary` | 12.0 | 32001.0 | 399.0 | Uses `distiller_stream_noun` structured via section headers (`block_heading_params`). |
| `output_v20_stream_noun_compact_paste` | 10.0 | 31953.0 | 212.0 | Uses `distiller_stream_noun` with a compact pointer paste strategy. |
| `output_v20_stream_sao` | 8.5 | 74740.0 | 1693.0 | Uses the `distiller_stream_sao` system prompt (Subject-Action-Object format). |
| `output_v20_stream_state` | 9.5 | 74720.0 | 1542.5 | Uses the `distiller_stream_state` system prompt. |
| `output_v20_stream_steps` | 10.5 | 74732.0 | 1897.5 | Uses the `distiller_stream_steps` system prompt. |
| `output_v20_stream_telemetry` | 8.5 | 74725.0 | 33066.5 | Uses the `distiller_stream_telemetry` system prompt. |
| `output_v20_summary` | 13.5 | 74904.0 | 763.0 | Uses the `distiller_system` prompt (similar to control). |
| `output_v20_ultra` | 13.5 | 74703.0 | 359.5 | Uses the `distiller_ultra_compact` system prompt (extreme conciseness). |
| `output_v20_ultra_brief` | 11.5 | 74651.0 | 202.5 | Uses the `distiller_ultra_brief` system prompt. |

---

## v0.21 — Preprocessing Pipeline Composition (Latest: 20260705T093541Z | Dataset: kaggle_ml/10)

**Control Experiment (`v21_full_pipe_baseline`):**
The full v21 composition enabler. It turns ON all funnel stages: char clean, temporal strip, full stacktrace extraction, Lark value extraction, and finishes with ghost projection (drain deduplication) before piping to stream_noun.

| ID | Score | Tokens In | Tokens Out | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `v21_full_pipe_baseline` | 7.33 | 25473.33 | 533.67 | Full compression pipeline enabled (char clean, temporal strip, trace/value extract, drain/ghost dedup). |
| `v21_full_pipe_nokv_linux` | 8.5 | 14928.5 | 606.5 | Full pipeline but skips value extraction and drain deduplication (focused on soft clean, temporal, and trace extraction). |
| `v21_indiv_clean_stream` | 12.0 | 47733.5 | 549.0 | Individual isolation: Baseline `stream_noun` distill with only character cleaning and temporal stripping active. |
| `v21_indiv_drain` | 11.5 | 17286.0 | 456.0 | Individual isolation: Only drain deduplication / ghost projection pipeline active. |
| `v21_indiv_extract` | 6.0 | 36186.5 | 700.0 | Individual isolation: Only value extraction pipeline active. |
| `v21_indiv_trace` | 7.0 | 47560.5 | 33092.0 | Individual isolation: Only stacktrace extraction pipeline active. |
| `v21_pair_drain_llm_05` | 9.0 | 17495.5 | 560.5 | Paired test: Drain deduplication tuned with block/budget ratio 0.5. |
| `v21_pair_drain_llm_07` | 12.5 | 18378.0 | 470.5 | Paired test: Drain deduplication tuned with block/budget ratio 0.7. |
| `v21_pair_extract_drain` | 8.5 | 10522.0 | 910.5 | Paired test: Value extraction combined with drain deduplication. |
| `v21_pair_trace_extract` | 6.5 | 36123.5 | 847.0 | Paired test: Stacktrace extraction combined with value extraction. |

---

## v0.22 — Character Cleaning & Ablations (Latest: 20260706T070241Z | Dataset: kaggle_ml/10)

**Control Experiment (`chars_v22_baseline`):**
The canonical baseline for v0.22 configurable char-cleaning grid search. It enables ALL masks (IP, Num, Punct, Split), enables ALL mid-stage cleaners (Box, Hex, Orphan lines, Special), and enables ALL soft cleaners (ANSI, Base64, Entropy, Paths, Prefix, Progress, Whitespace). Uses drain_sim_th=0.5.

| ID | Score | Tokens In | Tokens Out | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `chars_baseline_v2` | N/A | N/A | N/A | Baseline configuration for v2 char cleaning. |
| `chars_v22_baseline` | 7.14 | 8603.86 | 992.29 | Canonical baseline for v0.22 configurable char-cleaning. |
| `chars_v22_drain_tune_02_3` | 6.5 | 9327.5 | 784.5 | Tune drain-sim threshold to 0.2, depth to 3. |
| `chars_v22_drain_tune_04_4` | 7.5 | 9326.5 | 501.5 | Tune drain-sim threshold to 0.4, depth to 4. |
| `chars_v22_drain_tune_06_3` | 6.5 | 9508.0 | 635.0 | Tune drain-sim threshold to 0.6, depth to 3. |
| `chars_v22_hard_no_extended_masks` | 8.5 | 9684.5 | 541.5 | Disable drain extended masks. |
| `chars_v22_hard_no_ip` | 6.0 | 9603.0 | 727.0 | Disable lexical IP masking. |
| `chars_v22_hard_no_num` | 7.0 | 10937.5 | 638.0 | Disable lexical number removal. |
| `chars_v22_hard_no_punct` | 7.0 | 9715.0 | 431.5 | Disable lexical punctuation stripping. |
| `chars_v22_hard_no_split` | 6.0 | 9722.0 | 448.5 | Disable drain word splitting. |
| `chars_v22_mid_no_box` | 7.5 | 9775.0 | 574.5 | Disable mid-stage box stripping. |
| `chars_v22_mid_no_hex` | 7.0 | 9684.5 | 588.5 | Disable mid-stage hex stripping. |
| `chars_v22_mid_no_orphan_lines` | 8.0 | 9684.5 | 341.5 | Retain mid-stage orphan lines. |
| `chars_v22_mid_no_special` | 7.0 | 9966.0 | 621.5 | Disable mid-stage special character stripping. |
| `chars_v22_mid_orphan_chars_only` | 6.67 | 7408.5 | 483.5 | Retain only orphan characters in mid-stage cleaning. |
| `chars_v22_quirky_drain_extra_masks` | 7.0 | 8803.0 | 426.0 | Enable extra masks for drain. |
| `chars_v22_quirky_drain_on_ml` | 6.5 | 9508.0 | 600.0 | Enable drain on ML outputs. |
| `chars_v22_quirky_entropy_delete` | 7.0 | 5122.0 | 403.0 | Delete entropy in quirky config. |
| `chars_v22_quirky_extract_colon_kv` | 11.0 | 10372.0 | 336.0 | Enable extraction of colon-separated KVs. |
| `chars_v22_quirky_extract_pip_install` | 9.0 | 12257.0 | 366.0 | Enable heuristic for pip install extraction. |
| `chars_v22_quirky_no_drain_kv` | 7.0 | 5134.0 | 526.0 | Disable drain KV merge. |
| `chars_v22_quirky_no_mid_cleaning` | 8.5 | 9999.5 | 778.0 | Disable mid-stage cleaning completely. |
| `chars_v22_quirky_strict_kv_delimiters` | 9.0 | 13921.0 | 584.5 | Enforce strict KV delimiters. |
| `chars_v22_soft_no_ansi` | 7.0 | 9684.5 | 565.5 | Disable soft cleaning of ANSI codes. |
| `chars_v22_soft_no_base64` | 6.0 | 9684.5 | 612.5 | Disable soft cleaning of base64 strings. |
| `chars_v22_soft_no_entropy` | 8.0 | 9540.5 | 551.5 | Disable soft cleaning of entropy strings. |
| `chars_v22_soft_no_paths` | 7.5 | 9671.5 | 692.5 | Disable soft cleaning of file paths. |
| `chars_v22_soft_no_prefix` | 8.5 | 17531.5 | 525.5 | Disable soft cleaning of common prefixes. |
| `chars_v22_soft_no_progress` | 9.5 | 9698.5 | 523.0 | Disable soft cleaning of progress bars. |
| `chars_v22_soft_no_whitespace` | 7.0 | 9684.5 | 707.0 | Disable soft cleaning of whitespace. |
| `v21_full_pipe_baseline_v2` | 8.57 | 6341.14 | 9641.57 | Legacy v0.21 full pipeline baseline for comparison. |

---

## v0.23 — Length Routing & Pipeline V3 (Latest: 20260706T201006Z | Datasets: kaggle_ml/10, loghub_sample/linux)

**Control (`v23_full_pipe_baseline_v3`):** V3 orchestrator — soft → trace → KV (FULL ≥10k) → mid → inplace sanitize → ghost (RLE then sequence) → distill.

| ID | Eval | Score | Tokens In | Payload lines | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `v23_full_pipe_baseline_v3` | 10 | 9.0 | 2356 | 115 | Fixed: extract before sanitize; no orphan JSON |
| `v23_full_pipe_baseline_v3` | linux | 12.0 | 10369 | 590 | `[×N]` single-line RLE on auth spam |
| `v23_full_pipe_baseline_v3` | 10 (prior) | 10.38 | 7041 | 399 | Bug: sanitize before Lark |
| `v23_long_force_soft_drain_08` | — | 7.75 | 3967 | — | Long route; soft drain 0.8 |
| `v23_med_baseline` | — | 12.0 | 1486 | — | Medium route baseline |
| `v23_med_destructive_hard_clean` | — | 11.67 | 1304 | — | Medium + hard clean ablation |
| `v23_med_force_hard_drain_05` | — | 11.33 | 1486 | — | Medium + drain 0.5 |
| `v23_med_force_kv_extract` | — | 12.0 | 1284 | — | Medium + forced KV |
| `v23_med_no_ghost` | — | 12.5 | 1638 | — | Medium, no ghost |
| `v23_med_no_soft_clean` | — | 13.0 | 2249 | — | Medium, no soft clean |
| `v23_short_baseline` | — | 14.67 | 1684 | — | Short route |
| `v23_short_force_ghost` | — | 14.67 | 1684 | — | Short + ghost |
| `v23_short_force_llm` | — | 14.25 | 1718 | — | Short + LLM |
| `v23_very_short_baseline` | — | 8.33 | — | — | Very short passthrough |
| `v23_very_short_no_trace` | — | 7.33 | — | — | Very short, no trace |
| `v23_very_short_raw_trace` | — | 7.33 | — | — | Very short, raw trace |
