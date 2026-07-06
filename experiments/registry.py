"""Experiment registry."""

from log_guard.genai import DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_THINKING_LEVEL
from log_guard.preprocess.chars_v22_config import CHARS_V22_EXPERIMENT_IDS, CharsV22Config

DEFAULT_DISTILL_MODEL = "gemini-3.1-flash-lite"
DEFAULT_SEED = 42

_COMMON = {
    "judge_model": DEFAULT_JUDGE_MODEL,
    "judge_thinking_level": DEFAULT_JUDGE_THINKING_LEVEL,
}

EXPERIMENTS: dict[str, dict] = {
    # --- v0.1 (legacy) ---
    "baseline_gemini": {
        **_COMMON,
        "topic": "v0.1",
        "hypotheses": ["Full-context flash-lite distillation ceiling."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
    },
    "drain": {
        **_COMMON,
        "topic": "v0.1",
        "hypotheses": ["Drain3 compresses Kaggle noise before distillation."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_top_n": 40,
        "manifest_lines": 0,
    },
    "drain_hdbscan": {
        **_COMMON,
        "topic": "v0.1",
        "hypotheses": ["Drain → embed → UMAP → HDBSCAN surfaces anomalies."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_top_n": 40,
        "umap_dims": 5,
        "hdbscan_min_cluster_size": 5,
        "samples_per_cluster": 3,
        "anomaly_appendix_cap": 20,
    },
    "simpler_anomaly": {
        **_COMMON,
        "topic": "v0.1",
        "hypotheses": ["TF-IDF window outliers without Drain."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "window_minutes": 5,
        "tfidf_max_features": 5000,
        "ensemble_min_votes": 2,
    },
    # --- v0.2 ---
    "baseline_filtered": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Deterministic filter + Gemini beats raw baseline on tokens/quality."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
    },
    "baseline_ollama_phi": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Local phi3:3.8b distillation via Ollama (filtered log)."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.2,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
    },
    "baseline_ollama_llama32": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Local llama3.2:1b-instruct-q4_K_M distillation."],
        "model": "llama3.2:1b-instruct-q4_K_M",
        "backend": "ollama",
        "temperature": 0.2,
        "ollama_timeout": 1200.0,
    },
    "logwhisperer_phi": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["LogWhisperer-style phi3 summarize on filtered file."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.3,
        "ollama_timeout": 1800.0,
    },
    "drain_simpler_anomaly": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Drain templates + TF-IDF anomaly windows combined."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_top_n": 40,
        "window_minutes": 5,
        "tfidf_max_features": 5000,
        "ensemble_min_votes": 2,
    },
    "drain_filtered_lowsim": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Filter + Drain sim_th=0.35 + extra delimiters."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_top_n": 40,
        "drain_sim_th": 0.35,
        "drain_extra_delimiters": ["_", ":"],
    },
    "drain_filtered_masks": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Filter + Drain extended hex/uuid/path masks."],
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_top_n": 40,
        "drain_extended_masks": True,
        "drain_sim_th": 0.4,
    },
    "llama_mapreduce_gemini": {
        **_COMMON,
        "topic": "v0.2",
        "hypotheses": ["Llama 1b map (5 bullets/chunk) → Gemini reduce."],
        "map_model": "llama3.2:1b-instruct-q4_K_M",
        "reduce_model": DEFAULT_DISTILL_MODEL,
        "words_per_chunk": 1000,
        "temperature": 0.2,
    },
    # --- v0.3: LogWhisperer workflows + Ollama ctx/chunking retries ---
    "baseline_ollama_phi_v2": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["phi3 filtered + num_ctx=32768 fixes truncation vs v0.2."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.2,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
    },
    "baseline_ollama_llama32_v2": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["llama3.2 1b + num_ctx=32768 on filtered log."],
        "model": "llama3.2:1b-instruct-q4_K_M",
        "backend": "ollama",
        "temperature": 0.2,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
    },
    "baseline_ollama_phi_chunked": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["phi3 map 400w/chunk → Gemini reduce (ctx-safe)."],
        "map_model": "phi3:3.8b",
        "reduce_model": DEFAULT_DISTILL_MODEL,
        "reduce_backend": "google",
        "words_per_chunk": 400,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
        "temperature": 0.2,
    },
    "llama_mapreduce_gemini_v2": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["Llama map 400w/chunk + num_ctx=32768 → Gemini reduce."],
        "map_model": "llama3.2:1b-instruct-q4_K_M",
        "reduce_model": DEFAULT_DISTILL_MODEL,
        "reduce_backend": "google",
        "words_per_chunk": 400,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
        "temperature": 0.2,
    },
    "logwhisperer_phi_mapreduce": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["LogWhisperer follow workflow: phi chunk summarize → phi merge."],
        "map_model": "phi3:3.8b",
        "reduce_model": "phi3:3.8b",
        "reduce_backend": "ollama",
        "words_per_chunk": 400,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
        "temperature": 0.3,
    },
    "logwhisperer_phi_metrics": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["LogWhisperer metrics custom prompt on filtered log."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.3,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
    },
    "logwhisperer_phi_security": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["LogWhisperer security-analyst prompt on filtered log."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.3,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
    },
    "logwhisperer_phi_distill": {
        **_COMMON,
        "topic": "v0.3",
        "hypotheses": ["phi3 with LogGuard distiller prompt (format-aligned)."],
        "model": "phi3:3.8b",
        "backend": "ollama",
        "temperature": 0.2,
        "use_log_filter": True,
        "ollama_timeout": 1800.0,
        "ollama_num_ctx": 32768,
    },
}

_V04_COMMON = {
    **_COMMON,
    "topic": "v0.4",
    "model": DEFAULT_DISTILL_MODEL,
    "backend": "google",
    "temperature": 0.2,
}


def _v04_experiments() -> dict[str, dict]:
    """v0.4 experiment configs (compression pipeline stages)."""
    rle_masks = {"drain_extended_masks": True}
    return {
        # Phase 1
        "rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Filter → Drain RLE → Gemini compresses repeat loops."],
            "stages": ["filter", "rle"],
            **rle_masks,
        },
        "rle_trained_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Drain pre-trained on logs 1-9 → RLE → Gemini."],
            "stages": ["filter", "rle"],
            "use_drain_profile": True,
            **rle_masks,
        },
        "mask_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Tensor/entropy/JSON pre-mask → filter → RLE → Gemini."],
            "stages": ["mask", "filter", "rle"],
            **rle_masks,
        },
        "drain_masks_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["v0.2 drain_masks + RLE for further token reduction."],
            "stages": ["filter", "rle"],
            "drain_sim_th": 0.4,
            **rle_masks,
        },
        "filter_aggressive_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Aggressive entropy/progress filter → Gemini."],
            "stages": ["filter", "filter_aggressive"],
        },
        "path_prune_filter_gemini": {
            **_V04_COMMON,
            "hypotheses": ["site-packages path pruning → filter → Gemini."],
            "stages": ["path_prune", "filter"],
        },
        "warn_err_only_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Warnings/errors/metrics only → Gemini."],
            "stages": ["filter", "warn_err"],
            "payload_mode": "warn_err",
        },
        "sliding_dedup_filter_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Jaccard sliding dedup → filter → Gemini."],
            "stages": ["dedup", "filter"],
        },
        # Phase 2
        "structured_compact_gemini": {
            **_V04_COMMON,
            "hypotheses": ["RLE + structured schema prompt → Gemini."],
            "stages": ["filter", "rle"],
            "prompt_key": "structured",
            **rle_masks,
        },
        "facts_first_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Regex fact extract + RLE; Gemini polish-only."],
            "stages": ["filter", "rle"],
            "facts_first": True,
            "prompt_key": "polish",
            **rle_masks,
        },
        "compact_prompt_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Filtered log + minimal distiller prompt."],
            "stages": ["filter"],
            "prompt_key": "compact",
        },
        "fewshot_compact_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Filtered log + few-shot-only prompt."],
            "stages": ["filter"],
            "prompt_key": "fewshot",
        },
        "rle_mapreduce_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Deterministic RLE segment map → Gemini reduce."],
            "stages": ["filter", "rle"],
            "mode": "rle_mapreduce",
            "rle_chunk_lines": 25,
            **rle_masks,
        },
        # Phase 3
        "drain_lowsim_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["sim_th=0.35 + extra delimiters + RLE."],
            "stages": ["filter", "rle"],
            "drain_sim_th": 0.35,
            "drain_extra_delimiters": ["_", ":"],
            **rle_masks,
        },
        "drain_depth4_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["drain_max_depth=4 + RLE."],
            "stages": ["filter", "rle"],
            "drain_depth": 4,
            **rle_masks,
        },
        "drain_profile_masks_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Profile masks from logs 1-9 + RLE."],
            "stages": ["filter", "rle"],
            "use_drain_profile": True,
            **rle_masks,
        },
        "traceback_graph_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["Traceback graph compaction + RLE."],
            "stages": ["filter", "traceback_graph", "rle"],
            **rle_masks,
        },
        "first_last_n_rle_gemini": {
            **_V04_COMMON,
            "hypotheses": ["RLE with first/last param samples per block."],
            "stages": ["filter", "rle"],
            "rle_sample_lines": 2,
            **rle_masks,
        },
        "token_vocab_profile": {
            **_V04_COMMON,
            "hypotheses": ["Measurement: tag string density (no judge)."],
            "stages": ["filter", "rle"],
            "mode": "token_profile",
            **rle_masks,
        },
    }

def _v05_experiments() -> dict[str, dict]:
    """v0.5 experiment configs: local evidence extraction + Gemini reduce."""
    base = {
        **_COMMON,
        "topic": "v0.5",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "ollama_timeout": 900.0,
        "ollama_num_ctx": 8192,
        "evidence_chunk_chars": 6000,
        "map_temperature": 0.0,
        "reduce_model": DEFAULT_DISTILL_MODEL,
    }
    return {
        "llama_evidence_rle_reduce_gemini": {
            **base,
            "hypotheses": ["Llama extracts verbatim evidence from RLE payload; Gemini distills."],
            "stages": ["mask", "filter", "rle"],
            "append_priority_lines": True,
            "map_model": "llama3.2:1b-instruct-q4_K_M",
        },
        "phi_evidence_rle_reduce_gemini": {
            **base,
            "hypotheses": ["Phi extracts verbatim evidence from RLE payload; Gemini distills."],
            "stages": ["mask", "filter", "rle"],
            "append_priority_lines": True,
            "map_model": "phi3:3.8b",
        },
        "llama_evidence_warnerr_appendix_gemini": {
            **base,
            "hypotheses": ["Warn/err payload + priority appendix, then llama evidence extraction → Gemini distill."],
            "stages": ["filter", "warn_err"],
            "payload_mode": "warn_err",
            "append_priority_lines": True,
            "map_model": "llama3.2:1b-instruct-q4_K_M",
            "evidence_chunk_chars": 4000,
        },
    }

def _v06_experiments() -> dict[str, dict]:
    """v0.6 experiment configs: Gemini-only compact payload variants."""
    base = {
        **_COMMON,
        "topic": "v0.6",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "drain_extended_masks": True,
        "append_priority_lines": False,
    }
    return {
        "drain_compact_top20": {
            **base,
            "hypotheses": ["Compact drain templates (top20) + error lines keeps 14+ at low tokens."],
            "payload_mode": "drain_compact",
            "drain_top_n": 20,
            "drain_include_samples": False,
            "drain_include_error_lines": True,
        },
        "drain_compact_top30": {
            **base,
            "hypotheses": ["Compact drain templates (top30) + error lines."],
            "payload_mode": "drain_compact",
            "drain_top_n": 30,
            "drain_include_samples": False,
            "drain_include_error_lines": True,
        },
        "drain_compact_top30_manifest30": {
            **base,
            "hypotheses": ["Add small manifest prefix to restore objective/hardware context."],
            "payload_mode": "drain_compact",
            "drain_top_n": 30,
            "drain_include_samples": False,
            "drain_include_error_lines": True,
            "manifest_lines": 30,
        },
        "drain_compact_top20_with_sample": {
            **base,
            "hypotheses": ["One sample line per template helps completeness without big token cost."],
            "payload_mode": "drain_compact",
            "drain_top_n": 20,
            "drain_include_samples": True,
            "drain_include_error_lines": True,
        },
        "warn_err_manifest30": {
            **base,
            "hypotheses": ["warn_err (cheap) + small manifest restores completeness above 12."],
            "payload_mode": "warn_err",
            "manifest_lines": 30,
        },
        "warn_err_plus_drain_top15": {
            **base,
            "hypotheses": ["warn_err + compact drain top15 provides both metrics + global context cheaply."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 15,
        },
    }

def _v07_experiments() -> dict[str, dict]:
    """v0.7 experiment configs: Headroom compression and output constraints."""
    base = {
        **_COMMON,
        "topic": "v0.7",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
    }
    return {
        "warn_err_plus_drain_top15_headroom": {
            **base,
            "hypotheses": ["Best v0.6 payload + headroom compress reduces tokens without losing 14/15."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 15,
            "use_headroom": True,
        },
        "mask_rle_headroom": {
            **base,
            "hypotheses": ["mask→filter→rle then headroom; test if headroom improves over ~15k-token v0.4 RLE."],
            "stages": ["mask", "filter", "rle", "headroom"],
            "drain_extended_masks": True,
        },
        "warn_err_plus_drain_top12_manifest30": {
            **base,
            "hypotheses": ["v0.6 hybrid but smaller template list + manifest prefix for completeness."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 12,
            "manifest_lines": 30,
        },
        "warn_err_plus_drain_top18_manifest30": {
            **base,
            "hypotheses": ["v0.6 hybrid but bigger template list + manifest prefix to push to 15/15."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 18,
            "manifest_lines": 30,
        },
        "warn_err_plus_drain_top15_manifest30_priority": {
            **base,
            "hypotheses": ["v0.6 hybrid + manifest + priority appendix to fix missing hardware/truncation."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 15,
            "manifest_lines": 30,
            "append_priority_lines": True,
        },
        "warn_err_plus_drain_top15_priority_samples": {
            **base,
            "hypotheses": ["Add sample lines only for priority templates to restore context cheaply."],
            "payload_mode": "warn_err_plus_drain",
            "drain_top_n": 15,
            "drain_include_samples": True,
            "drain_include_samples_priority_only": True,
        },
    }


_V08_COMMON = {
    **_COMMON,
    "topic": "v0.8",
    "model": DEFAULT_DISTILL_MODEL,
    "backend": "google",
    "temperature": 0.2,
}


def _v08_experiments() -> dict[str, dict]:
    """v0.8: output constraining + semantic centroids + signature-only payloads."""
    rle_masks = {"drain_extended_masks": True}
    return {
        "sig_only_rle_ultra": {
            **_V08_COMMON,
            "hypotheses": ["Strip loguru scaffolding to signatures, then RLE; constrain distiller output."],
            "stages": ["filter", "signature_only", "rle"],
            "prompt_key": "ultra",
            **rle_masks,
        },
        "semantic_centroids_ultra": {
            **_V08_COMMON,
            "hypotheses": ["Semantic clustering selects diverse centroid-nearest evidence lines; constrain distiller output."],
            "stages": ["filter", "semantic_centroids"],
            "semantic_n_clusters": 40,
            "semantic_per_cluster": 2,
            "prompt_key": "ultra",
        },
        "sig_only_semantic_centroids_ultra": {
            **_V08_COMMON,
            "hypotheses": ["Signature-only reduces token waste before centroid selection; constrain distiller output."],
            "stages": ["filter", "signature_only", "semantic_centroids"],
            "semantic_n_clusters": 40,
            "semantic_per_cluster": 2,
            "prompt_key": "ultra",
        },
    }


_V09_COMMON = {
    **_COMMON,
    "topic": "v0.9",
    "model": DEFAULT_DISTILL_MODEL,
    "backend": "google",
    "temperature": 0.2,
}

# Strict normalization funnel before warn_err (order matters).
_V09_FUNNEL = ["signature_only", "mask", "global_dedup"]


def _v09_experiments() -> dict[str, dict]:
    """v0.9: fixed pipeline funnel + traceback context + YAML output schema."""
    hybrid = {
        "payload_mode": "warn_err_plus_drain",
        "drain_top_n": 15,
        "warn_err_normalize": True,
    }
    return {
        "funnel_warnerr_drain": {
            **_V09_COMMON,
            "hypotheses": [
                "signature→mask→global_dedup→warn_err(dedup)→drain fixes timestamp dupes; default markdown prompt.",
            ],
            "preprocess_stages": _V09_FUNNEL,
            **hybrid,
        },
        "funnel_warnerr_drain_yaml": {
            **_V09_COMMON,
            "hypotheses": [
                "Same funnel + strict YAML output schema (no prose filler; phase lines ≠ faults).",
            ],
            "preprocess_stages": _V09_FUNNEL,
            "prompt_key": "yaml",
            **hybrid,
        },
        "funnel_traceback_yaml": {
            **_V09_COMMON,
            "hypotheses": [
                "Funnel + traceback ±5 context injection + YAML output for error_coverage.",
            ],
            "preprocess_stages": _V09_FUNNEL,
            "traceback_context": 5,
            "prompt_key": "yaml",
            **hybrid,
        },
        "funnel_sig_mask_warnerr_drain": {
            **_V09_COMMON,
            "hypotheses": [
                "Sig+mask only (no global dedup) to isolate dedup contribution.",
            ],
            "preprocess_stages": ["signature_only", "mask"],
            **hybrid,
        },
    }


_V10_COMMON = {
    **_COMMON,
    "topic": "v0.10",
    "model": DEFAULT_DISTILL_MODEL,
    "backend": "google",
    "temperature": 0.2,
}

_V10_FUNNEL = ["signature_only", "mask", "global_dedup"]
_V10_HYBRID = {
    "preprocess_stages": _V10_FUNNEL,
    "payload_mode": "warn_err_plus_drain",
    "drain_top_n": 15,
    "warn_err_normalize": True,
}


def _v10_experiments() -> dict[str, dict]:
    """v0.10: facts binding, headroom-first layering, concise output, payload variants."""
    return {
        "facts_funnel_concise": {
            **_V10_COMMON,
            "hypotheses": [
                "v0.9 funnel + bound facts block + concise formal markdown (no takeaway/purge).",
            ],
            "facts_first": True,
            "prompt_key": "concise_formal",
            **_V10_HYBRID,
        },
        "facts_funnel_no_drain": {
            **_V10_COMMON,
            "hypotheses": ["Bound facts + warn_err only (no drain templates)."],
            "facts_first": True,
            "include_drain": False,
            "prompt_key": "facts_polish",
            **_V10_HYBRID,
        },
        "headroom_first_facts_layer": {
            **_V10_COMMON,
            "hypotheses": [
                "Headroom CCR on funnel text first, then layer bound facts + warn_err recovery.",
            ],
            "headroom_first": True,
            "headroom_profile": "agent-90",
            "headroom_target_ratio": 0.3,
            "facts_first": True,
            "layer_warn_err": True,
            "preprocess_stages": _V10_FUNNEL,
            "warn_err_normalize": True,
            "prompt_key": "facts_polish",
        },
        "headroom_payload_facts": {
            **_V10_COMMON,
            "hypotheses": ["Hybrid payload → Headroom compress → prepend bound facts (facts not compressed)."],
            "facts_first": True,
            "use_headroom": True,
            "headroom_profile": "agent-90",
            "prompt_key": "facts_polish",
            **_V10_HYBRID,
        },
        "funnel_ref_index": {
            **_V10_COMMON,
            "hypotheses": [
                "Line-indexed payload; distiller copies verbatim lines via hints (reference mode).",
            ],
            "payload_mode": "indexed_ref",
            "preprocess_stages": _V10_FUNNEL,
            "warn_err_normalize": True,
            "prompt_key": "ref_index",
        },
        "funnel_strip_punct": {
            **_V10_COMMON,
            "hypotheses": ["Strip punctuation/spaces from payload to test token inflation hypothesis."],
            "strip_punctuation": True,
            "prompt_key": "minimal",
            **_V10_HYBRID,
        },
        "funnel_word_vocab": {
            **_V10_COMMON,
            "hypotheses": ["Encode top-15 long tokens with 2-char codes prepended as VOCAB."],
            "word_vocab": True,
            "word_vocab_top_n": 15,
            "prompt_key": "minimal",
            **_V10_HYBRID,
        },
        "facts_polish_minimal": {
            **_V10_COMMON,
            "hypotheses": ["Bound facts + minimal distiller prompt (short system + output)."],
            "facts_first": True,
            "include_drain": False,
            "prompt_key": "minimal",
            "user_prefix": "Format payload:",
            **_V10_HYBRID,
        },
    }


def _v11_experiments() -> dict[str, dict]:
    _common = {**_COMMON, "topic": "v0.11", "model": DEFAULT_DISTILL_MODEL, "backend": "google", "temperature": 0.2}
    return {
        "headroom_log_baseline_gemini": {
            **_common,
            "hypotheses": [
                "Headroom LogCompressor (deterministic) on raw log → Gemini distill; "
                "compare vs baseline_gemini on same eval log.",
            ],
        },
        "loghub_funnel_longtail": {
            **_common,
            "hypotheses": [
                "Fix 'Top-N frequency trap' on system logs: keep top drain templates for background + "
                "bottom-N rare drain clusters for long-tail anomalies.",
            ],
            "preprocess_stages": ["signature_only", "mask", "global_dedup"],
            "payload_mode": "warn_err_plus_drain",
            "warn_err_normalize": True,
            "drain_top_n": 10,
            "drain_tail_n": 10,
            "drain_include_samples": True,
        },
        "loghub_funnel_longtail_ctx3": {
            **_common,
            "hypotheses": [
                "Long-tail drain + broader anomaly heuristics and ±3 context around extracted anomalies.",
            ],
            "preprocess_stages": ["signature_only", "mask", "global_dedup"],
            "payload_mode": "warn_err_plus_drain",
            "warn_err_normalize": True,
            "warn_err_context_window": 3,
            "drain_top_n": 10,
            "drain_tail_n": 10,
            "drain_include_samples": True,
        },
    }


def _v12_experiments() -> dict[str, dict]:
    _common = {**_COMMON, "topic": "v0.12", "model": DEFAULT_DISTILL_MODEL, "backend": "google", "temperature": 0.2}
    _funnel = {
        "preprocess_stages": ["signature_only", "mask", "global_dedup"],
        "payload_mode": "warn_err_plus_drain",
        "warn_err_normalize": True,
        "drain_top_n": 10,
        "drain_tail_n": 10,
        "drain_include_samples": True,
    }
    _longtail_inline = {
        "payload_mode": "warn_err_plus_inline_drain",
        "warn_err_normalize": True,
        "warn_err_context_window": 2,
        "drain_tail_n": 10,
        "prompt_key": "chrono",
    }
    return {
        "v012_control": {
            **_common,
            "hypotheses": [
                "v0.12 control: same funnel as loghub_funnel_longtail (top+tail drain) for delta baseline.",
            ],
            **_funnel,
        },
        "v012_chrono_prompt": {
            **_common,
            "hypotheses": [
                "Isolate distiller prompt: chronological step-only output on unchanged funnel payload.",
            ],
            **_funnel,
            "prompt_key": "chrono",
        },
        "v012_chrono_dedup_counts": {
            **_common,
            "hypotheses": [
                "Temporal/structural strip + global dedup with (×N) counts instead of deletion.",
            ],
            "preprocess_stages": ["temporal_strip", "signature_only", "mask", "dedup_counts"],
            "payload_mode": "warn_err_plus_drain",
            "warn_err_normalize": True,
            "drain_top_n": 10,
            "drain_tail_n": 10,
            "drain_include_samples": True,
            "prompt_key": "chrono",
        },
        "v012_chrono_inline_drain": {
            **_common,
            "hypotheses": [
                "Inline chronological Drain timeline [×N] <DRAIN:id> instead of separate template appendix.",
            ],
            "preprocess_stages": ["signature_only", "mask", "global_dedup"],
            **_longtail_inline,
        },
        "v012_traceback_preserve": {
            **_common,
            "hypotheses": [
                "Preserve full traceback blocks (not TRACE graph collapse) with ±3 context.",
            ],
            "preprocess_stages": ["traceback_preserve", "signature_only", "mask", "global_dedup"],
            **_funnel,
            "traceback_context_after": 3,
        },
        "v012_chrono_full": {
            **_common,
            "hypotheses": [
                "Full v0.12: temporal strip, traceback preserve, dedup counts, inline drain, "
                "anomaly-first scan, chrono prompt.",
            ],
            "preprocess_stages": [
                "temporal_strip",
                "traceback_preserve",
                "signature_only",
                "mask",
                "dedup_counts",
            ],
            "traceback_context_after": 3,
            "anomaly_first": True,
            **_longtail_inline,
            "warn_err_context_window": 3,
        },
    }


def _v13_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.13",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
    }
    _drain = {
        "payload_mode": "drain_dedup",
        "frequent_only_rle": True,
        "drain_extended_masks": True,
        "drain_sim_th": 0.20,
        "drain_depth": 3,
        "drain_max_children": 10,
    }
    return {
        "drain_control_clean": {
            **_common,
            "hypotheses": [
                "Control: temporal/structural text clean only; no DRAIN, no filter, no deletion.",
            ],
            "payload_mode": "clean_lines",
        },
        "drain_rle": {
            **_common,
            "hypotheses": [
                "Phase 1: soft DRAIN (sim_th=0.20, depth=3) + frequent-only RLE (no [×1] tax).",
            ],
            **_drain,
        },
        "drain_rle_soft": {
            **_common,
            "hypotheses": [
                "Explicit soft DRAIN config — same as drain_rle after v0.13 in-place fix.",
            ],
            **_drain,
        },
        "drain_rle_nostrip": {
            **_common,
            "hypotheses": [
                "Phase 1 without temporal strip — isolate cleaning vs DRAIN geometry.",
            ],
            "temporal_strip": False,
            **_drain,
        },
        "drain_rle_jaccard_tpl": {
            **_common,
            "hypotheses": [
                "Phase 1+2: DRAIN RLE then merge similar templates via Jaccard (threshold 0.85).",
            ],
            **_drain,
            "template_jaccard_threshold": 0.85,
        },
        "drain_rle_jaccard_low": {
            **_common,
            "hypotheses": [
                "Phase 1+2: Jaccard template merge at 0.65 (more aggressive dedup).",
            ],
            **_drain,
            "template_jaccard_threshold": 0.65,
        },
        "drain_rle_jaccard_vlow": {
            **_common,
            "hypotheses": [
                "Phase 1+2: Jaccard template merge at 0.50 (very aggressive dedup).",
            ],
            **_drain,
            "template_jaccard_threshold": 0.50,
        },
        "drain_rle_semantic_tpl": {
            **_common,
            "hypotheses": [
                "Phase 1+3: DRAIN RLE then merge templates via TF-IDF cosine (0.85).",
            ],
            **_drain,
            "template_semantic_threshold": 0.85,
        },
        "drain_rle_semantic_low": {
            **_common,
            "hypotheses": [
                "Phase 1+3: TF-IDF template merge at 0.65.",
            ],
            **_drain,
            "template_semantic_threshold": 0.65,
        },
        "drain_rle_semantic_vlow": {
            **_common,
            "hypotheses": [
                "Phase 1+3: TF-IDF template merge at 0.50.",
            ],
            **_drain,
            "template_semantic_threshold": 0.50,
        },
        "drain_rle_sequence": {
            **_common,
            "hypotheses": [
                "Phase 1 + sequence collapse (raw singles, no [×1] fallback).",
            ],
            **_drain,
            "sequence_collapse": True,
            "sequence_max_pattern_len": 3,
        },
        "drain_rle_extmasks": {
            **_common,
            "hypotheses": [
                "Legacy ID — extended/full lexical masks now default on all drain_rle_*.",
            ],
            **_drain,
        },
    }


def _v14_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.14",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
        "warn_err_normalize": True,
    }
    _drain = {"payload_mode": "drain_dedup", "prompt_key": "stream"}
    return {
        "drain_v14_control": {
            **_common,
            "hypotheses": ["Control: temporal strip + clean lines (same baseline as v0.13)."],
            "payload_mode": "clean_lines",
        },
        "drain_v14_twopass": {
            **_common,
            "hypotheses": [
                "Two-pass anomaly: extract on raw lines before filter + on filtered lines, merge dedup.",
            ],
            "skip_filter": False,
            "twopass_anomaly": True,
            "warn_err_context_window": 2,
            "payload_mode": "clean_lines",
        },
        "drain_v14_stream": {
            **_common,
            "hypotheses": [
                "Ultra stream prompt: no sections/headers, chronological telegraphic compression only.",
            ],
            "payload_mode": "clean_lines",
            "prompt_key": "stream",
        },
        "drain_v14_rle_mask": {
            **_common,
            "hypotheses": [
                "DRAIN RLE replacer with <MASK> tokens + stream distiller prompt.",
            ],
            **_drain,
        },
        "drain_v14_patterns": {
            **_common,
            "hypotheses": [
                "External error patterns (temp/patterns.txt) via single-pass anomaly prefix.",
            ],
            "use_pattern_file": True,
            "anomaly_extract": True,
            "warn_err_context_window": 2,
            "payload_mode": "clean_lines",
        },
        "drain_v14_lenfilter": {
            **_common,
            "hypotheses": [
                "Drop lines longer than 500 chars before strip (garbage/base64 blobs).",
            ],
            "max_line_len": 500,
            "payload_mode": "clean_lines",
        },
        "drain_v14_full": {
            **_common,
            "hypotheses": [
                "Combined: two-pass anomaly + patterns + len filter + DRAIN RLE <MASK> + stream prompt.",
            ],
            "skip_filter": False,
            "twopass_anomaly": True,
            "use_pattern_file": True,
            "max_line_len": 500,
            "warn_err_context_window": 2,
            **_drain,
        },
    }


def _v15_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.15",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
        "payload_mode": "clean_lines",
        "prompt_key": "stream",
    }
    _extract_all = {
        "value_extract": True,
        "extract_kv": True,
        "extract_dict": True,
        "extract_tensor": True,
        "extract_entropy": True,
        "min_hash_line_len": 80,
    }
    return {
        "drain_v15_control": {
            **_common,
            "hypotheses": [
                "Control: temporal strip + clean lines + stream chronological prompt.",
            ],
        },
        "drain_v15_kv": {
            **_common,
            "hypotheses": [
                "Key=value metric extraction only; hash heavy lines in-place.",
            ],
            "value_extract": True,
            "extract_kv": True,
            "hash_mode": "inplace",
        },
        "drain_v15_dict": {
            **_common,
            "hypotheses": [
                "Stack-balanced dict/JSON block extraction; hash heavy lines in-place.",
            ],
            "value_extract": True,
            "extract_dict": True,
            "hash_mode": "inplace",
        },
        "drain_v15_tensor": {
            **_common,
            "hypotheses": [
                "Tensor/array scrubbing (shape/dtype metadata); hash heavy lines in-place.",
            ],
            "value_extract": True,
            "extract_tensor": True,
            "hash_mode": "inplace",
        },
        "drain_v15_entropy": {
            **_common,
            "hypotheses": [
                "High Shannon-entropy token replacement; hash heavy lines in-place.",
            ],
            "value_extract": True,
            "extract_entropy": True,
            "hash_mode": "inplace",
        },
        "drain_v15_all_inplace": {
            **_common,
            "hypotheses": [
                "All extractors combined; in-place [HASH_*] placeholders visible to distiller.",
            ],
            **_extract_all,
            "hash_mode": "inplace",
        },
        "drain_v15_oob": {
            **_common,
            "hypotheses": [
                "All extractors; hashes stripped from payload; OOB appendix after distillation.",
            ],
            **_extract_all,
            "hash_mode": "strip",
            "paste_strategy": "oob",
        },
        "drain_v15_keep_params": {
            **_common,
            "hypotheses": [
                "All extractors but preserve count=1 (rare) lines and ML keyword lines verbatim.",
            ],
            **_extract_all,
            "hash_mode": "inplace",
            "keep_rare": True,
            "keep_ml_keywords": True,
        },
        "drain_v15_line_anchor": {
            **_common,
            "hypotheses": [
                "Strip hashes from payload; numbered lines; inject hashes via line-range post-process.",
            ],
            **_extract_all,
            "hash_mode": "strip",
            "line_number_payload": True,
            "paste_strategy": "line_anchor",
        },
        "drain_v15_pointer": {
            **_common,
            "hypotheses": [
                "All extractors; [HASH_*] pointers kept in payload (reducer preserves pointers).",
            ],
            **_extract_all,
            "hash_mode": "pointer",
        },
        "drain_v15_fuzzy": {
            **_common,
            "hypotheses": [
                "Strip hashes; two-pointer fuzzy alignment injects hashes after distillation.",
            ],
            **_extract_all,
            "hash_mode": "strip",
            "paste_strategy": "fuzzy",
        },
    }


def _v16_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.16",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "prompt_key": "stream",
    }
    _dict_extract = {
        "value_extract": True,
        "extract_dict": True,
        "hash_mode": "inplace",
        "min_hash_line_len": 80,
    }
    return {
        "chars_v16_control": {
            **_common,
            "hypotheses": [
                "Control: Kaggle header strip + basic clean_line only (no char_clean, no temporal).",
            ],
            "char_clean": False,
            "temporal_strip": False,
        },
        "chars_v16_simple": {
            **_common,
            "hypotheses": [
                "Simple char clean: ANSI/control, progress collapse, float-array mask, ws→tab.",
            ],
            "char_clean": True,
            "char_clean_preset": "simple",
            "temporal_strip": False,
        },
        "chars_v16_full": {
            **_common,
            "hypotheses": [
                "Simple char clean + temporal strip (timestamps/PIDs/hex).",
            ],
            "char_clean": True,
            "char_clean_preset": "full",
            "temporal_strip": True,
        },
        "chars_v16_special": {
            **_common,
            "hypotheses": [
                "Full char clean + special-char strip (remove []{}^ etc after extraction path).",
            ],
            "char_clean": True,
            "char_clean_preset": "special",
            "temporal_strip": True,
        },
        "chars_v16_extract_dict": {
            **_common,
            "hypotheses": [
                "v0.15-best dict extraction + simple char clean (values extracted before special strip).",
            ],
            "char_clean": True,
            "char_clean_preset": "simple",
            "temporal_strip": False,
            **_dict_extract,
        },
        "chars_v16_extract_full": {
            **_common,
            "hypotheses": [
                "Dict extraction + simple char clean + temporal strip.",
            ],
            "char_clean": True,
            "char_clean_preset": "full",
            "temporal_strip": True,
            **_dict_extract,
        },
        "chars_v16_extract_special": {
            **_common,
            "hypotheses": [
                "Dict extraction + full char clean + special-char strip.",
            ],
            "char_clean": True,
            "char_clean_preset": "special",
            "temporal_strip": True,
            **_dict_extract,
        },
        "chars_v16_special_extra": {
            **_common,
            "hypotheses": [
                "Special strip + remove delimiter punctuation (., _, /, \\, ,, :, -).",
            ],
            "char_clean": True,
            "char_clean_preset": "special_extra",
            "temporal_strip": True,
        },
        "chars_v16_special_nonum": {
            **_common,
            "hypotheses": [
                "Special extra + strip all numeric literals from payload.",
            ],
            "char_clean": True,
            "char_clean_preset": "special_nonum",
            "temporal_strip": True,
        },
    }


def _v17_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.17",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
        "prompt_key": "stream",
        "frequent_only_rle": True,
        "drain_extended_masks": True,
        "drain_sim_th": 0.20,
        "drain_depth": 3,
        "drain_max_children": 10,
    }
    _drain_lexical = {
        "payload_mode": "drain_dedup",
        "lexical_mask": True,
    }
    return {
        "drain_v17_control": {
            **_common,
            "hypotheses": ["Control: temporal strip + clean lines + stream prompt."],
            "payload_mode": "clean_lines",
        },
        "drain_v17_aggressive_clean": {
            **_common,
            "hypotheses": [
                "Full lexical mask → soft DRAIN → frequent-only RLE (masked payload).",
            ],
            **_drain_lexical,
        },
        "drain_v17_ghost_projection": {
            **_common,
            "hypotheses": [
                "Ghost projection: cluster on lexical copy, RLE on raw originals.",
            ],
            "payload_mode": "ghost_projection",
        },
        "drain_v17_lark_ghost": {
            **_common,
            "hypotheses": [
                "Lark dict <MASK> → ghost projection → frequent-only RLE.",
            ],
            "payload_mode": "ghost_projection",
            "lark_dict_mask": True,
        },
        "drain_v17_jaccard_low": {
            **_common,
            "hypotheses": ["Aggressive clean + Jaccard template merge 0.65."],
            **_drain_lexical,
            "template_jaccard_threshold": 0.65,
        },
        "drain_v17_jaccard_vlow": {
            **_common,
            "hypotheses": ["Aggressive clean + Jaccard template merge 0.50."],
            **_drain_lexical,
            "template_jaccard_threshold": 0.50,
        },
        "drain_v17_semantic_low": {
            **_common,
            "hypotheses": ["Aggressive clean + TF-IDF template merge 0.65."],
            **_drain_lexical,
            "template_semantic_threshold": 0.65,
        },
        "drain_v17_semantic_vlow": {
            **_common,
            "hypotheses": ["Aggressive clean + TF-IDF template merge 0.50."],
            **_drain_lexical,
            "template_semantic_threshold": 0.50,
        },
        "drain_v17_lexical_nonum": {
            **_common,
            "hypotheses": [
                "Full lexical mask + remove all numbers → soft DRAIN → freq-only RLE.",
            ],
            **_drain_lexical,
            "lexical_remove_numbers": True,
        },
        "drain_v17_ghost_lexical_nonum": {
            **_common,
            "hypotheses": [
                "Ghost projection with full lexical mask + strip all numerics on clustering copy.",
            ],
            "payload_mode": "ghost_projection",
            "lexical_remove_numbers": True,
        },
    }


def _v18_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.18",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
        "prompt_key": "stream",
        "value_extract": True,
        "hash_mode": "pointer",
        "paste_strategy": "pointer",
        "min_hash_line_len": 40,
    }
    _lark_ex = {
        "extract_mode": "lark_exhaustive",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
    }
    _exhaustive = {
        "extract_mode": "exhaustive_total",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
        "extract_kv": True,
        "extract_tensor": True,
        "extract_entropy": True,
    }
    return {
        "values_v18_control": {
            **_common,
            "hypotheses": ["Control: temporal strip + clean lines (no extraction)."],
            "value_extract": False,
        },
        "values_v18_line_anchor_block": {
            **_common,
            "hypotheses": [
                "Lark dict/list/tuple + 300-line block headers (pointers on header only).",
            ],
            **_lark_ex,
            "block_size": 300,
            "paste_strategy": "line_anchor_block",
        },
        "values_v18_lark_basic": {
            **_common,
            "hypotheses": ["Lark dict-only extraction + line-anchor paste."],
            "extract_mode": "lark_basic",
            "extract_dict": True,
        },
        "values_v18_lark_exhaustive": {
            **_common,
            "hypotheses": ["Lark dict/list/tuple extraction + line-anchor paste."],
            **_lark_ex,
        },
        "values_v18_exhaustive_total": {
            **_common,
            "hypotheses": ["Lark + manual kv/tensor/entropy extractors."],
            **_exhaustive,
        },
        "values_v18_replace": {
            **_common,
            "hypotheses": [
                "Exhaustive extractors; replace entire line with pointer when extractable.",
            ],
            **_exhaustive,
            "line_replace": True,
            "min_hash_line_len": 0,
        },
        "values_v18_group_kv_close": {
            **_common,
            "hypotheses": ["Manual KV extract only; merge consecutive KV lines before hash."],
            "extract_mode": "manual",
            "extract_kv": True,
            "group_kv_close": True,
        },
        "values_v18_group_kv_buffer": {
            **_common,
            "hypotheses": [
                "Exhaustive extract; stack-merge every 10 cumulative keys across hash lines into one dict.",
            ],
            **_exhaustive,
            "group_hash_buffer": 10,
            "minimal_pointer": True,
            "paste_strategy": "none",
        },
        "values_v18_minimal": {
            **_common,
            "hypotheses": [
                "Exhaustive + hash stack 10 keys + short [H#id] payload; keys inlined post-distill.",
            ],
            **_exhaustive,
            "group_hash_buffer": 10,
            "short_hash": True,
            "minimal_pointer": True,
            "paste_strategy": "minimal_keys",
        },
        "values_v18_exhaustive_line_anchor": {
            **_common,
            "hypotheses": [
                "Exhaustive extract (lines intact) + block headers; hashes pasted post-distill.",
            ],
            **_exhaustive,
            "block_size": 300,
            "extract_block_header_only": True,
            "paste_strategy": "line_anchor_block",
        },
        "values_v18_exhaustive_anchor_merge": {
            **_common,
            "hypotheses": [
                "Exhaustive + key-stack merge 10 + block payload + ### Block N summary;"
                " Available params (merged groups + summaries) appended post-distill.",
            ],
            **_exhaustive,
            "prompt_key": "block_stream",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_block_header_only": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_total_brackets": {
            **_common,
            "hypotheses": [
                "Exhaustive extractors; monotonic [#1], [#2], … pointers inline (no footer paste).",
            ],
            **_exhaustive,
            "pointer_format": "bracket",
            "paste_strategy": "none",
        },
        "values_v18_exhaustive_ref": {
            **_common,
            "hypotheses": ["Exhaustive extractors; pointers as [Ref 1], [Ref 2], …"],
            **_exhaustive,
            "pointer_format": "ref",
        },
        "values_v18_line_anchor_concise": {
            **_common,
            "hypotheses": [
                "Lark exhaustive + 300-line blocks + short [H#] pointers; line-anchor paste.",
            ],
            **_lark_ex,
            "block_size": 300,
            "short_hash": True,
            "paste_strategy": "line_anchor_block",
        },
        "values_v18_exhaustive_anchor_merge_redacted": {
            **_common,
            "hypotheses": [
                "Redacted anchor: extract to DB, remove hashed lines, ### Block N summary,"
                " paste merged params post-distill.",
            ],
            **_exhaustive,
            "prompt_key": "block_stream",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_anchor_merge_noreplace": {
            **_common,
            "hypotheses": [
                "Redacted anchor but KV-only lines stay inline; dict/json/tensor lines removed.",
            ],
            **_exhaustive,
            "prompt_key": "block_stream",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "extract_kv_keep_inline": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_anchor_merge_nokv": {
            **_common,
            "hypotheses": [
                "Redacted anchor with lark exhaustive only (no manual KV/tensor/entropy extractors).",
            ],
            **_lark_ex,
            "prompt_key": "block_stream",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_anchor_merge_instructed": {
            **_common,
            "hypotheses": [
                "Redacted anchor + prompt note that params are pasted manually afterwards.",
            ],
            **_exhaustive,
            "prompt_key": "block_stream_instructed",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_anchor_merge_instructed_more": {
            **_common,
            "hypotheses": [
                "Redacted anchor + full redacted-log instruction (structural events only).",
            ],
            **_exhaustive,
            "prompt_key": "block_stream_redacted",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_anchor_merge_line_noun": {
            **_common,
            "hypotheses": [
                "Redacted anchor + ### Block N headings with telegraphic noun-phrase bullets.",
            ],
            **_exhaustive,
            "prompt_key": "block_stream_noun",
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
        },
        "values_v18_exhaustive_total_brackets_noun": {
            **_common,
            "hypotheses": [
                "Exhaustive + [#N] inline pointers + stream_noun distiller prompt.",
            ],
            **_exhaustive,
            "pointer_format": "bracket",
            "prompt_key": "stream_noun",
            "paste_strategy": "none",
        },
        "values_v18_exhaustive_total_brackets_noun_instructed": {
            **_common,
            "hypotheses": [
                "Brackets [#N] + stream_noun with pointer semantics instruction.",
            ],
            **_exhaustive,
            "pointer_format": "bracket",
            "prompt_key": "stream_noun_instructed",
            "paste_strategy": "none",
        },
        "values_v18_exhaustive_total_merged_brackets_noun": {
            **_common,
            "hypotheses": [
                "Brackets [#N] + key-stack merge 10 + stream_noun prompt.",
            ],
            **_exhaustive,
            "pointer_format": "bracket",
            "group_hash_buffer": 10,
            "prompt_key": "stream_noun",
            "paste_strategy": "none",
        },
        "values_v18_line_anchor_time_3000": {
            **_common,
            "hypotheses": [
                "Exhaustive line-anchor blocks split every 3000 elapsed seconds (not fixed lines).",
            ],
            **_exhaustive,
            "block_mode": "time",
            "block_time_sec": 3000,
            "block_size": 300,
            "extract_block_header_only": True,
            "prompt_key": "block_stream",
            "paste_strategy": "line_anchor_block",
        },
        "values_v18_line_anchor_chars_20k": {
            **_common,
            "hypotheses": [
                "Exhaustive line-anchor blocks split every ~20k chars (word-boundary aware).",
            ],
            **_exhaustive,
            "block_mode": "chars",
            "block_char_budget": 20000,
            "block_size": 300,
            "extract_block_header_only": True,
            "prompt_key": "block_stream",
            "paste_strategy": "line_anchor_block",
        },
    }


def _v19_experiments() -> dict[str, dict]:
    _common = {
        **_COMMON,
        "topic": "v0.19",
        "eval_id": "stacktraces",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "char_clean": True,
        "char_clean_preset": "simple",
        "prompt_key": "stream",
        "truncate_warnings": True,
        "warn_max_len": 60,
    }
    _stack_base = {
        "stacktrace_mode": "type_message",
    }
    _ghost = {
        "payload_mode": "ghost_projection",
        "temporal_strip": True,
        "frequent_only_rle": True,
        "drain_extended_masks": True,
        "drain_sim_th": 0.20,
        "drain_depth": 3,
        "drain_max_children": 10,
        "stacktrace_lexical": True,
    }
    return {
        "trace_v19_control": {
            **_common,
            "hypotheses": [
                "Control: simple char clean + stream prompt; warnings truncated to 60 chars.",
            ],
        },
        "trace_v19_type_message": {
            **_common,
            "hypotheses": ["Extract type + message for every exception along each trace."],
            **_stack_base,
            "stacktrace_mode": "type_message",
        },
        "trace_v19_frames": {
            **_common,
            "hypotheses": ["Frame chain (a → b → c) plus type + message per exception."],
            "stacktrace_mode": "frames",
        },
        "trace_v19_close_lines": {
            **_common,
            "hypotheses": ["Close frame lines around crash site + type + message."],
            "stacktrace_mode": "close_lines",
            "stacktrace_close_context": 2,
        },
        "trace_v19_last_only": {
            **_common,
            "hypotheses": ["Only the last exception in a chained traceback."],
            "stacktrace_mode": "last_only",
        },
        "trace_v19_first_last": {
            **_common,
            "hypotheses": ["First frame, last frame, and error message."],
            "stacktrace_mode": "first_last",
        },
        "trace_v19_sentry": {
            **_common,
            "hypotheses": [
                "Sentry heuristic: first frame + [... N hidden ...] + last frame + error.",
            ],
            "stacktrace_mode": "sentry",
        },
        "trace_v19_lexical_drain": {
            **_common,
            "hypotheses": [
                "Stack lexical mask (<LNUM>/<MEM>/<DIR>) then ghost-projection DRAIN.",
            ],
            **_ghost,
        },
        "trace_v19_type_lexical": {
            **_common,
            "hypotheses": ["Type+message extraction then stack lexical masking (no DRAIN)."],
            **_stack_base,
            "stacktrace_lexical": True,
        },
        "trace_v19_schema_gemini": {
            **_common,
            "hypotheses": ["Gemini schema-only crash JSON extraction (no full trace in output)."],
            "prompt_key": "schema_trace",
            "user_prefix": "Extract crash schemas as JSON array from:",
        },
        "trace_v19_schema_det": {
            **_common,
            "hypotheses": ["Deterministic per-trace schema JSON; bypass distiller LLM."],
            "stacktrace_mode": "schema_det",
            "skip_distill": True,
        },
        "trace_v19_hash_trace": {
            **_common,
            "hypotheses": ["Type+message in payload; full trace hashed to extracted_values.json."],
            "stacktrace_mode": "hash_trace",
            "stacktrace_hash": True,
        },
        "trace_v19_rtk_hash": {
            **_common,
            "hypotheses": [
                "RTK block capture + type+message + [HASH_] pointer for full trace.",
            ],
            "stacktrace_mode": "rtk_hash",
            "stacktrace_hash": True,
        },
        "trace_v19_type_patterns": {
            **_common,
            "hypotheses": [
                "Basic type+message extraction + helpers/patterns.txt matchers for edge traces.",
            ],
            **_stack_base,
            "stacktrace_mode": "type_message",
            "stacktrace_extended_patterns": True,
        },
        "trace_v19_schema_telegraphic": {
            **_common,
            "hypotheses": [
                "Deterministic telegraphic inline: [T#] Type: 'msg' @ file:line (func); bypass LLM.",
            ],
            "stacktrace_mode": "schema_det_telegraphic",
            "skip_distill": True,
        },
        "trace_v19_schema_table": {
            **_common,
            "hypotheses": [
                "Deterministic Markdown table across all traces; bypass LLM.",
            ],
            "stacktrace_mode": "schema_det_table",
            "skip_distill": True,
        },
        "trace_v19_schema_tuple": {
            **_common,
            "hypotheses": [
                "Deterministic S-expression tuple T#(Type, msg, file:line, func); bypass LLM.",
            ],
            "stacktrace_mode": "schema_det_tuple",
            "skip_distill": True,
        },
    }


def _v20_experiments() -> dict[str, dict]:
    """v0.20: same cleaned-log payload; isolate distiller output format only."""
    _common = {
        **_COMMON,
        "topic": "v0.20",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
    }
    _payload_only = {
        "hypotheses": [
            "Cleaned log payload (Kaggle strip + clean_line); output format is the only variable.",
        ],
    }
    return {
        "output_v20_control": {
            **_common,
            "hypotheses": [
                "Control: cleaned log + basic four-section summary (distiller_system).",
            ],
            "prompt_key": "default",
        },
        "output_v20_summary": {
            **_common,
            **_payload_only,
            "prompt_key": "summary",
            "hypotheses": [
                "Basic summary: Manifest / Chronological Registry / Fault Registry / Signal Purge.",
            ],
        },
        "output_v20_minimal": {
            **_common,
            **_payload_only,
            "prompt_key": "minimal",
            "hypotheses": [
                "Minimal sections: Manifest, Chronological, Warnings, Faults, Metrics (no takeaway).",
            ],
        },
        "output_v20_minimal_compact": {
            **_common,
            **_payload_only,
            "prompt_key": "minimal_compact",
            "hypotheses": [
                "Compact one-line system prompt for the same four core LogGuard sections.",
            ],
        },
        "output_v20_ultra": {
            **_common,
            **_payload_only,
            "prompt_key": "ultra",
            "hypotheses": [
                "Ultra-compact: max 12 bullets total across four sections; traceback type only.",
            ],
        },
        "output_v20_ultra_brief": {
            **_common,
            **_payload_only,
            "prompt_key": "ultra_brief",
            "hypotheses": [
                "Ultra-brief: single Summary section, max 8 one-line bullets.",
            ],
        },
        "output_v20_json": {
            **_common,
            **_payload_only,
            "prompt_key": "json",
            "hypotheses": [
                "Structured JSON extraction (manifest/events/warnings/faults/metrics).",
            ],
        },
        "output_v20_chrono": {
            **_common,
            **_payload_only,
            "prompt_key": "chrono",
            "hypotheses": [
                "Chronological numbered steps + Manifest/Warnings/Faults/Metrics sections.",
            ],
        },
        "output_v20_stream": {
            **_common,
            **_payload_only,
            "prompt_key": "stream",
            "hypotheses": [
                "Stream: telegraphic chronological text, no section headers.",
            ],
        },
        "output_v20_stream_telemetry": {
            **_common,
            **_payload_only,
            "prompt_key": "stream_telemetry",
            "hypotheses": [
                "Stream telemetry: single markdown bullet list, no headers.",
            ],
        },
        "output_v20_stream_steps": {
            **_common,
            **_payload_only,
            "prompt_key": "stream_steps",
            "hypotheses": [
                "Stream steps: [Step 1] … one major event per line.",
            ],
        },
        "output_v20_stream_state": {
            **_common,
            **_payload_only,
            "prompt_key": "stream_state",
            "hypotheses": [
                "Stream state: flat list of state transitions only.",
            ],
        },
        "output_v20_stream_noun": {
            **_common,
            **_payload_only,
            "prompt_key": "stream_noun",
            "hypotheses": [
                "Stream noun: telegraphic noun-phrase bullets.",
            ],
        },
        "output_v20_stream_sao": {
            **_common,
            **_payload_only,
            "prompt_key": "stream_sao",
            "hypotheses": [
                "Stream SAO: Subject-Action-Object sentences, newline-separated.",
            ],
        },
        "output_v20_event_brief": {
            **_common,
            **_payload_only,
            "prompt_key": "event_brief",
            "hypotheses": [
                "Event brief: minified DSL arrow chains with xN RLE.",
            ],
        },
        "output_v20_event": {
            **_common,
            **_payload_only,
            "prompt_key": "event",
            "hypotheses": [
                "Event prose: 1–2 sentences per major phase, no arrow DSL.",
            ],
        },
        "output_v20_stream_noun_compact_paste": {
            **_common,
            "hypotheses": [
                "Exhaustive extract + compact Extracted Values paste + stream_noun distiller.",
            ],
            "value_extract": True,
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_list": True,
            "extract_tuple": True,
            "extract_kv": True,
            "extract_tensor": True,
            "extract_entropy": True,
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "pointer_format": "bracket",
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
            "prompt_key": "stream_noun",
        },
        "output_v20_stream_noun_block_summary": {
            **_common,
            "hypotheses": [
                "Exhaustive extract + line-anchor blocks + one-sentence block summary (stream_noun_summary).",
            ],
            "value_extract": True,
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_list": True,
            "extract_tuple": True,
            "extract_kv": True,
            "extract_tensor": True,
            "extract_entropy": True,
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "pointer_format": "bracket",
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
            "prompt_key": "stream_noun_summary",
        },
    }


def _v21_experiments() -> dict[str, dict]:
    """v0.21 prior validation — integrate trace, extract, drain before v0.22 chars ablations."""
    from log_guard.preprocess.chars_v22_config import baseline_v2_exp_cfg

    _common = {
        **_COMMON,
        "topic": "v0.21",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "temporal_strip": True,
        "prompt_key": "stream_noun",
        "length_route": False,
    }
    _soft = {
        "char_clean": True,
        "char_clean_preset": "full",
    }
    _exhaustive = {
        "extract_mode": "exhaustive_total",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
        "extract_kv": True,
        "extract_tensor": True,
        "extract_entropy": True,
    }
    _extract_redacted = {
        "value_extract": True,
        **_exhaustive,
        "prompt_key": "stream_noun",
        "block_size": 300,
        "group_hash_buffer": 10,
        "short_hash": True,
        "pointer_format": "bracket",
        "extract_line_remove": True,
        "ignore_hash_prompt": True,
        "paste_strategy": "block_heading_params",
    }
    _drain_balanced = {
        "payload_mode": "ghost_projection",
        "lexical_mask": True,
        "drain_slug_masks": True,
        "drain_extended_masks": True,
        "drain_sim_th": 0.7,
        "drain_depth": 8,
        "drain_max_children": 10,
        "frequent_only_rle": True,
        "drain_kv_merge": True,
    }
    return {
        # Stage 0 — individuals
        "v21_indiv_clean_stream": {
            **_common,
            **_soft,
            "hypotheses": ["Soft char clean + temporal strip → stream_noun (baseline)."],
        },
        "v21_indiv_trace": {
            **_common,
            **_soft,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            "preserve_trace_markers": True,
            "hypotheses": ["Soft clean + telegraphic [T#] trace replacement → stream_noun."],
        },
        "v21_indiv_extract": {
            **_common,
            **_soft,
            **_extract_redacted,
            "hypotheses": ["Soft clean + redacted exhaustive extract + block paste."],
        },
        "v21_indiv_drain": {
            **_common,
            **_soft,
            **_drain_balanced,
            "hypotheses": ["Soft clean + ghost drain (balanced 0.7/8) with [#N]/[T#] slug masks."],
        },
        # Stage 1 — pairs
        "v21_pair_trace_extract": {
            **_common,
            **_soft,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            "preserve_trace_markers": True,
            **_extract_redacted,
            "hypotheses": ["Trace telegraphic + redacted extract (first intersection test)."],
        },
        "v21_pair_extract_drain": {
            **_common,
            **_soft,
            **_extract_redacted,
            **_drain_balanced,
            "hypotheses": ["Redacted extract → ghost drain; validate [#N] clustering."],
        },
        "v21_pair_drain_llm_05": {
            **_common,
            **_soft,
            "payload_mode": "ghost_projection",
            "lexical_mask": True,
            "drain_slug_masks": True,
            "drain_sim_th": 0.5,
            "drain_depth": 6,
            "frequent_only_rle": True,
            "hypotheses": ["Drain sim_th=0.5 → stream_noun (Kaggle grammar check)."],
        },
        "v21_pair_drain_llm_07": {
            **_common,
            **_soft,
            "payload_mode": "ghost_projection",
            "lexical_mask": True,
            "drain_slug_masks": True,
            "drain_sim_th": 0.7,
            "drain_depth": 8,
            "frequent_only_rle": True,
            "hypotheses": ["Drain sim_th=0.7 → stream_noun (stricter template match)."],
        },
        # Stage 2 — full pipe
        "v21_full_pipe_baseline": {
            **_common,
            **_soft,
            "length_route": True,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            "preserve_trace_markers": True,
            **_extract_redacted,
            **_drain_balanced,
            "hypotheses": [
                "Full v0.21 pipe: soft clean, route by length, trace, extract, ghost, stream_noun.",
            ],
        },
        "v21_full_pipe_baseline_v2": {
            **_common,
            "topic": "v0.22",
            "length_route": True,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            "preserve_trace_markers": True,
            "value_extract": True,
            "extract_mode": "exhaustive_total",
            "extract_dict": True,
            "extract_list": True,
            "extract_tuple": True,
            "extract_kv": True,
            "extract_tensor": True,
            "extract_entropy": True,
            "block_size": 300,
            "group_hash_buffer": 10,
            "short_hash": True,
            "pointer_format": "bracket",
            "extract_line_remove": True,
            "ignore_hash_prompt": True,
            "paste_strategy": "block_heading_params",
            "payload_mode": "ghost_projection",
            "drain_slug_masks": True,
            "frequent_only_rle": True,
            "drain_max_children": 10,
            **baseline_v2_exp_cfg(),
            "hypotheses": [
                "Full pipe v2: chars_baseline_v2 + trace + KV + ghost + drain-KV merge + judge always.",
            ],
        },
        "v21_full_pipe_nokv_linux": {
            **_common,
            **_soft,
            "length_route": True,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            **_extract_redacted,
            **_drain_balanced,
            "extract_kv": False,
            "hypotheses": ["Full pipe with KV extraction disabled (linux stability check)."],
        },
        "v21_full_pipe_phi3": {
            **_common,
            **_soft,
            "length_route": True,
            "stacktrace_mode": "schema_det_telegraphic",
            "stacktrace_extended_patterns": True,
            "preserve_trace_markers": True,
            **_extract_redacted,
            **_drain_balanced,
            "model": "phi3:3.8b",
            "backend": "ollama",
            "ollama_timeout": 1800.0,
            "ollama_num_ctx": 32768,
            "hypotheses": [
                "Full v0.21 pipe with local phi3:3.8b distiller (register only; do not batch-run).",
            ],
        },
    }


def _v22_experiments() -> dict[str, dict]:
    """v0.22 character ablation suite — full v0.21 pipe + CharsV22Config toggles."""
    from log_guard.preprocess.chars_v22_config import (
        CHARS_V22_ABLATIONS,
        CharsV22Config,
        baseline_v2_exp_cfg,
    )

    _common = {
        **_COMMON,
        "topic": "v0.22",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "prompt_key": "stream_noun",
        "length_route": True,
        "stacktrace_mode": "schema_det_telegraphic",
        "stacktrace_extended_patterns": True,
        "preserve_trace_markers": True,
        "value_extract": True,
        "extract_mode": "exhaustive_total",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
        "extract_kv": True,
        "extract_tensor": True,
        "extract_entropy": True,
        "block_size": 300,
        "group_hash_buffer": 10,
        "short_hash": True,
        "pointer_format": "bracket",
        "extract_line_remove": True,
        "ignore_hash_prompt": True,
        "paste_strategy": "block_heading_params",
        "payload_mode": "ghost_projection",
        "lexical_mask": True,
        "drain_slug_masks": True,
        "frequent_only_rle": True,
        "drain_max_children": 10,
    }
    _baseline = {**_common, **CharsV22Config.baseline().to_exp_cfg()}
    _baseline_v2 = {**_common, **baseline_v2_exp_cfg()}
    exps: dict[str, dict] = {
        "chars_v22_baseline": {
            **_baseline,
            "hypotheses": [
                "Full v0.22 pipe: all char phases ON, drain sim_th=0.7 depth=8.",
            ],
        },
        "chars_baseline_v2": {
            **_baseline_v2,
            "hypotheses": [
                "Canonical v2 char baseline: shrapnel orphans, KV defaults, drain-KV merge.",
            ],
        },
    }
    for abl_id, override in CHARS_V22_ABLATIONS.items():
        exps[abl_id] = {
            **_baseline,
            **override,
            "hypotheses": [f"v0.22 ablation: {abl_id}."],
        }
    return exps


def _v23_experiments() -> dict[str, dict]:
    """v0.23 length-routing validation suite (four-tier pipe + strict extract gating)."""
    from log_guard.preprocess.chars_v22_config import baseline_v2_exp_cfg

    _base = {
        **_COMMON,
        "topic": "v0.23",
        "model": DEFAULT_DISTILL_MODEL,
        "backend": "google",
        "temperature": 0.2,
        "skip_filter": True,
        "prompt_key": "stream_noun",
        "length_route_v23": True,
        **CharsV22Config.baseline().to_exp_cfg(),
        "stacktrace_mode": "schema_det_telegraphic",
        "stacktrace_extended_patterns": True,
        "preserve_trace_markers": True,
        "value_extract": True,
        "extract_mode": "exhaustive_total",
        "extract_dict": True,
        "extract_list": True,
        "extract_tuple": True,
        "extract_kv": True,
        "extract_tensor": True,
        "extract_entropy": True,
        "block_size": 300,
        "group_hash_buffer": 10,
        "short_hash": True,
        "pointer_format": "bracket",
        "extract_line_remove": True,
        "ignore_hash_prompt": True,
        "paste_strategy": "block_heading_params",
        "payload_mode": "ghost_projection",
        "frequent_only_rle": True,
        "drain_slug_masks": True,
        "drain_max_children": 10,
    }
    return {
        "v23_short_baseline": {
            **_base,
            "hypotheses": ["SHORT route: soft + trace → EXIT (aws_security_synth ~3.8k)."],
        },
        "v23_short_force_ghost": {
            **_base,
            "force_ghost": True,
            "hypotheses": ["SHORT + forced soft ghost 0.8 — expect readable text scramble."],
        },
        "v23_med_no_ghost": {
            **_base,
            "force_no_ghost": True,
            "hypotheses": ["MEDIUM without ghost — repetitive CI spam remains inline."],
        },
        "v23_med_baseline": {
            **_base,
            "hypotheses": ["MEDIUM route: soft + trace + ghost 0.8 → EXIT (cicd ~13k)."],
        },
        "v23_med_force_hard_drain_05": {
            **_base,
            "drain_sim_th": 0.5,
            "hypotheses": ["MEDIUM + hard drain 0.5 without LLM — unreadable fragments."],
        },
        "v23_long_force_soft_drain_08": {
            **_base,
            "drain_sim_th": 0.8,
            "hypotheses": ["FULL (10) + soft drain 0.8 + LLM — under-compression risk."],
        },
        "v23_char_med_baseline": {
            **_base,
            "hypotheses": ["Control duplicate of v23_med_baseline (char phase ON)."],
        },
        "v23_med_destructive_hard_clean": {
            **_base,
            "force_hard_clean_inplace": True,
            "hypotheses": ["MEDIUM + in-place <NUM>/<IP> before ghost — literal mask leak."],
        },
        "v23_med_force_kv_extract": {
            **_base,
            "force_kv_extract": True,
            "hypotheses": ["MEDIUM + forced KV extract without LLM — unreadable [#N] holes."],
        },
        "v23_med_no_soft_clean": {
            **_base,
            "skip_soft_clean": True,
            "hypotheses": ["MEDIUM with soft clean OFF — ANSI/progress shatters drain."],
        },
        "v23_very_short_baseline": {
            **_base,
            "hypotheses": ["VERY_SHORT + trace telegraphic (tiny_trace_synth)."],
        },
        "v23_very_short_no_trace": {
            **_base,
            "stacktrace_mode": None,
            "hypotheses": ["VERY_SHORT ablation: trace disabled via stacktrace_mode=None."],
        },
        "v23_very_short_raw_trace": {
            **_base,
            "skip_stacktrace_extract": True,
            "hypotheses": ["VERY_SHORT: soft only, raw traceback preserved (no telegraphic)."],
        },
        "v23_short_force_llm": {
            **_base,
            "force_llm": True,
            "hypotheses": ["SHORT + forced full LLM on 3.8k log — cost vs context tradeoff."],
        },
        "v23_full_pipe_baseline_v3": {
            **_base,
            **baseline_v2_exp_cfg(),
            "entropy_delete": True,
            "paste_strategy": "block_heading_params",
            "prompt_key": "stream_noun",
            "hypotheses": [
                "Pipeline v3: v2 baseline + 1500/3k/10k routing + entropy delete + inplace drain masks.",
            ],
        },
    }


EXPERIMENTS.update(_v04_experiments())
EXPERIMENTS.update(_v05_experiments())
EXPERIMENTS.update(_v06_experiments())
EXPERIMENTS.update(_v07_experiments())
EXPERIMENTS.update(_v08_experiments())
EXPERIMENTS.update(_v09_experiments())
EXPERIMENTS.update(_v10_experiments())
EXPERIMENTS.update(_v11_experiments())
EXPERIMENTS.update(_v12_experiments())
EXPERIMENTS.update(_v13_experiments())
EXPERIMENTS.update(_v14_experiments())
EXPERIMENTS.update(_v15_experiments())
EXPERIMENTS.update(_v16_experiments())
EXPERIMENTS.update(_v17_experiments())
EXPERIMENTS.update(_v18_experiments())
EXPERIMENTS.update(_v19_experiments())
EXPERIMENTS.update(_v20_experiments())
EXPERIMENTS.update(_v21_experiments())
EXPERIMENTS.update(_v22_experiments())
EXPERIMENTS.update(_v23_experiments())

V21_EXPERIMENT_IDS = [
    "v21_indiv_clean_stream",
    "v21_indiv_trace",
    "v21_indiv_extract",
    "v21_indiv_drain",
    "v21_pair_trace_extract",
    "v21_pair_extract_drain",
    "v21_pair_drain_llm_05",
    "v21_pair_drain_llm_07",
    "v21_full_pipe_baseline",
    "v21_full_pipe_baseline_v2",
    "v21_full_pipe_nokv_linux",
    "v21_full_pipe_phi3",
]

V21_PROBE_EVAL_IDS = ["10", "linux"]

V21_STAGE0_IDS = V21_EXPERIMENT_IDS[:4]
V21_STAGE1_IDS = V21_EXPERIMENT_IDS[4:8]
V21_STAGE2_IDS = V21_EXPERIMENT_IDS[8:]

V22_EXPERIMENT_IDS = CHARS_V22_EXPERIMENT_IDS
V22_PROBE_EVAL_IDS = ["10", "linux"]
V22_BASELINE_REEVAL_EVAL_IDS = ["10", "linux", "cicd_docker_pytest_synth", "aws_security_synth"]
V22_SMOKE_EXPERIMENT_IDS = ["chars_v22_baseline"]

V22_FULL_PIPE_KV_RUNS: list[tuple[str, str]] = [
    ("chars_baseline_v2", "10"),
    ("chars_v22_quirky_no_drain_kv", "10"),
]

V23_EXPERIMENT_IDS = [
    "v23_short_baseline",
    "v23_short_force_ghost",
    "v23_med_no_ghost",
    "v23_med_baseline",
    "v23_med_force_hard_drain_05",
    "v23_long_force_soft_drain_08",
    "v23_char_med_baseline",
    "v23_med_destructive_hard_clean",
    "v23_med_force_kv_extract",
    "v23_med_no_soft_clean",
    "v23_very_short_baseline",
    "v23_very_short_no_trace",
    "v23_very_short_raw_trace",
    "v23_short_force_llm",
    "v23_full_pipe_baseline_v3",
]

# (experiment_id, eval_id) pairs for all_v0.23_length_validation batch.
V23_VALIDATION_RUNS: list[tuple[str, str]] = [
    ("v23_short_baseline", "aws_security_synth"),
    ("v23_short_force_ghost", "aws_security_synth"),
    ("v23_med_no_ghost", "cicd_docker_pytest_synth"),
    ("v23_med_baseline", "cicd_docker_pytest_synth"),
    ("v23_med_force_hard_drain_05", "cicd_docker_pytest_synth"),
    ("v23_long_force_soft_drain_08", "10"),
    ("v23_char_med_baseline", "cicd_docker_pytest_synth"),
    ("v23_med_destructive_hard_clean", "cicd_docker_pytest_synth"),
    ("v23_med_force_kv_extract", "cicd_docker_pytest_synth"),
    ("v23_med_no_soft_clean", "cicd_docker_pytest_synth"),
    ("v23_very_short_baseline", "tiny_trace_synth"),
    ("v23_very_short_no_trace", "tiny_trace_synth"),
    ("v23_very_short_raw_trace", "tiny_trace_synth"),
    ("v23_short_force_llm", "aws_security_synth"),
]

V23_SMOKE_RUNS: list[tuple[str, str]] = [
    ("v23_short_baseline", "aws_security_synth"),
    ("v23_med_baseline", "cicd_docker_pytest_synth"),
    ("v23_very_short_baseline", "tiny_trace_synth"),
]

V20_EXPERIMENT_IDS = [
    "output_v20_control",
    "output_v20_summary",
    "output_v20_minimal",
    "output_v20_minimal_compact",
    "output_v20_ultra",
    "output_v20_ultra_brief",
    "output_v20_json",
    "output_v20_chrono",
    "output_v20_stream",
]

V20_NEW_EXPERIMENT_IDS = [
    "output_v20_stream_telemetry",
    "output_v20_stream_steps",
    "output_v20_stream_state",
    "output_v20_stream_noun",
    "output_v20_stream_sao",
    "output_v20_event_brief",
    "output_v20_event",
    "output_v20_stream_noun_compact_paste",
    "output_v20_stream_noun_block_summary",
]

V20_PROBE_EVAL_IDS = ["10", "linux"]

V19_EXPERIMENT_IDS = [
    "trace_v19_control",
    "trace_v19_type_message",
    "trace_v19_frames",
    "trace_v19_close_lines",
    "trace_v19_last_only",
    "trace_v19_first_last",
    "trace_v19_sentry",
    "trace_v19_lexical_drain",
    "trace_v19_type_lexical",
    "trace_v19_schema_gemini",
    "trace_v19_schema_det",
    "trace_v19_hash_trace",
    "trace_v19_rtk_hash",
    "trace_v19_type_patterns",
    "trace_v19_schema_telegraphic",
    "trace_v19_schema_table",
    "trace_v19_schema_tuple",
]

V19_NEW_EXPERIMENT_IDS = [
    "trace_v19_type_patterns",
    "trace_v19_schema_telegraphic",
    "trace_v19_schema_table",
    "trace_v19_schema_tuple",
]

V19_PROBE_EVAL_IDS = ["stacktraces"]

# Cross-version baselines on stacktraces.txt (exp 11).
V19_CROSS_RUN_EXPERIMENT_IDS = [
    "values_v18_exhaustive_total",
    "drain_v17_ghost_projection",
    "chars_v16_special_extra",
    "drain_rle_semantic_vlow",
]

V18_EXPERIMENT_IDS = [
    "values_v18_control",
    "values_v18_line_anchor_block",
    "values_v18_lark_basic",
    "values_v18_lark_exhaustive",
    "values_v18_exhaustive_total",
    "values_v18_replace",
    "values_v18_group_kv_close",
    "values_v18_group_kv_buffer",
    "values_v18_minimal",
    "values_v18_exhaustive_line_anchor",
    "values_v18_exhaustive_anchor_merge",
    "values_v18_exhaustive_ref",
    "values_v18_exhaustive_total_brackets",
    "values_v18_line_anchor_concise",
    "values_v18_exhaustive_anchor_merge_redacted",
    "values_v18_exhaustive_anchor_merge_noreplace",
    "values_v18_exhaustive_anchor_merge_nokv",
    "values_v18_exhaustive_anchor_merge_instructed",
    "values_v18_exhaustive_anchor_merge_instructed_more",
    "values_v18_exhaustive_anchor_merge_line_noun",
    "values_v18_exhaustive_total_brackets_noun",
    "values_v18_exhaustive_total_brackets_noun_instructed",
    "values_v18_exhaustive_total_merged_brackets_noun",
    "values_v18_line_anchor_time_3000",
    "values_v18_line_anchor_chars_20k",
]

V18_ANCHOR_REDACTED_IDS = [
    "values_v18_exhaustive_anchor_merge_redacted",
    "values_v18_exhaustive_anchor_merge_noreplace",
    "values_v18_exhaustive_anchor_merge_nokv",
    "values_v18_exhaustive_anchor_merge_instructed",
    "values_v18_exhaustive_anchor_merge_instructed_more",
    "values_v18_exhaustive_anchor_merge_line_noun",
]

V18_BRACKETS_NOUN_IDS = [
    "values_v18_exhaustive_total_brackets_noun",
    "values_v18_exhaustive_total_brackets_noun_instructed",
    "values_v18_exhaustive_total_merged_brackets_noun",
]

V18_BLOCK_CHUNK_IDS = [
    "values_v18_line_anchor_time_3000",
    "values_v18_line_anchor_chars_20k",
]

V18_NEW_EXPERIMENT_PROBE_IDS = [
    *V18_ANCHOR_REDACTED_IDS,
    *V18_BRACKETS_NOUN_IDS,
    *V18_BLOCK_CHUNK_IDS,
]

V18_LINUX_KV_BUFFER_RERUN_IDS = ["values_v18_group_kv_buffer"]

# Incomplete judge runs from v0.18 new-experiment probe (distill ok, judge missing).
V18_FAILED_PROBE_RERUN: list[tuple[str, str]] = [
    ("values_v18_exhaustive_anchor_merge_nokv", "linux"),
    ("values_v18_exhaustive_anchor_merge_instructed", "10"),
    ("values_v18_exhaustive_anchor_merge_instructed", "linux"),
    ("values_v18_exhaustive_anchor_merge_instructed_more", "10"),
    ("values_v18_exhaustive_anchor_merge_instructed_more", "linux"),
    ("values_v18_exhaustive_anchor_merge_line_noun", "10"),
    ("values_v18_exhaustive_anchor_merge_line_noun", "linux"),
    ("values_v18_exhaustive_total_merged_brackets_noun", "linux"),
]

V18_NEW_OR_FIXED_IDS = [
    "values_v18_exhaustive_anchor_merge",
    "values_v18_exhaustive_total_brackets",
    *V18_NEW_EXPERIMENT_PROBE_IDS,
]

V18_PROBE_EVAL_IDS = ["10", "linux"]

V17_EXPERIMENT_IDS = [
    "drain_v17_control",
    "drain_v17_aggressive_clean",
    "drain_v17_ghost_projection",
    "drain_v17_lark_ghost",
    "drain_v17_jaccard_low",
    "drain_v17_jaccard_vlow",
    "drain_v17_semantic_low",
    "drain_v17_semantic_vlow",
    "drain_v17_lexical_nonum",
    "drain_v17_ghost_lexical_nonum",
]

V17_PROBE_EVAL_IDS = ["10", "linux"]

V16_EXPERIMENT_IDS = [
    "chars_v16_control",
    "chars_v16_simple",
    "chars_v16_full",
    "chars_v16_special",
    "chars_v16_special_extra",
    "chars_v16_special_nonum",
    "chars_v16_extract_dict",
    "chars_v16_extract_full",
    "chars_v16_extract_special",
]

V16_PROBE_EVAL_IDS = ["10", "linux"]

V15_EXPERIMENT_IDS = [
    "drain_v15_control",
    "drain_v15_kv",
    "drain_v15_dict",
    "drain_v15_tensor",
    "drain_v15_entropy",
    "drain_v15_all_inplace",
    "drain_v15_oob",
    "drain_v15_keep_params",
    "drain_v15_line_anchor",
    "drain_v15_pointer",
    "drain_v15_fuzzy",
]

V15_PROBE_EVAL_IDS = ["10", "linux"]

V14_EXPERIMENT_IDS = [
    "drain_v14_control",
    "drain_v14_twopass",
    "drain_v14_stream",
    "drain_v14_rle_mask",
    "drain_v14_patterns",
    "drain_v14_lenfilter",
    "drain_v14_full",
]

V14_PROBE_EVAL_IDS = ["10", "linux"]

V13_EXPERIMENT_IDS = [
    "drain_control_clean",
    "drain_rle",
    "drain_rle_soft",
    "drain_rle_nostrip",
    "drain_rle_jaccard_tpl",
    "drain_rle_jaccard_low",
    "drain_rle_jaccard_vlow",
    "drain_rle_semantic_tpl",
    "drain_rle_semantic_low",
    "drain_rle_semantic_vlow",
    "drain_rle_sequence",
    "drain_rle_extmasks",
]

# v0.13 probe: run each experiment on 10.txt + linux.txt (no multi-eval aggregate).
V13_PROBE_EVAL_IDS = ["10", "linux"]

V12_EXPERIMENT_IDS = [
    "v012_control",
    "v012_chrono_prompt",
    "v012_chrono_dedup_counts",
    "v012_chrono_inline_drain",
    "v012_traceback_preserve",
    "v012_chrono_full",
]

V11_EXPERIMENT_IDS = [
    "headroom_log_baseline_gemini",
    "loghub_funnel_longtail",
    "loghub_funnel_longtail_ctx3",
]

V01_EXPERIMENT_IDS = [
    "baseline_gemini",
    "drain",
    "drain_hdbscan",
    "simpler_anomaly",
]

V02_EXPERIMENT_IDS = [
    "baseline_filtered",
    "baseline_ollama_phi",
    "baseline_ollama_llama32",
    "logwhisperer_phi",
    "drain_simpler_anomaly",
    "drain_filtered_lowsim",
    "drain_filtered_masks",
    "llama_mapreduce_gemini",
]

V03_EXPERIMENT_IDS = [
    "baseline_ollama_phi_v2",
    "baseline_ollama_llama32_v2",
    "baseline_ollama_phi_chunked",
    "llama_mapreduce_gemini_v2",
    "logwhisperer_phi_mapreduce",
    "logwhisperer_phi_metrics",
    "logwhisperer_phi_security",
    "logwhisperer_phi_distill",
]

V04_EXPERIMENT_IDS = [
    "rle_gemini",
    "rle_trained_gemini",
    "mask_rle_gemini",
    "drain_masks_rle_gemini",
    "filter_aggressive_gemini",
    "path_prune_filter_gemini",
    "warn_err_only_gemini",
    "sliding_dedup_filter_gemini",
    "structured_compact_gemini",
    "facts_first_gemini",
    "compact_prompt_gemini",
    "fewshot_compact_gemini",
    "rle_mapreduce_gemini",
    "drain_lowsim_rle_gemini",
    "drain_depth4_rle_gemini",
    "drain_profile_masks_rle_gemini",
    "traceback_graph_rle_gemini",
    "first_last_n_rle_gemini",
    "token_vocab_profile",
]

V05_EXPERIMENT_IDS = [
    "llama_evidence_rle_reduce_gemini",
    "phi_evidence_rle_reduce_gemini",
    "llama_evidence_warnerr_appendix_gemini",
]

V06_EXPERIMENT_IDS = [
    "drain_compact_top20",
    "drain_compact_top30",
    "drain_compact_top30_manifest30",
    "drain_compact_top20_with_sample",
    "warn_err_manifest30",
    "warn_err_plus_drain_top15",
]

V07_EXPERIMENT_IDS = [
    "warn_err_plus_drain_top15_headroom",
    "mask_rle_headroom",
    "warn_err_plus_drain_top12_manifest30",
    "warn_err_plus_drain_top18_manifest30",
    "warn_err_plus_drain_top15_manifest30_priority",
    "warn_err_plus_drain_top15_priority_samples",
]

V08_EXPERIMENT_IDS = [
    "sig_only_rle_ultra",
    "semantic_centroids_ultra",
    "sig_only_semantic_centroids_ultra",
]

V09_EXPERIMENT_IDS = [
    "funnel_warnerr_drain",
    "funnel_warnerr_drain_yaml",
    "funnel_traceback_yaml",
    "funnel_sig_mask_warnerr_drain",
]

V10_EXPERIMENT_IDS = [
    "facts_funnel_concise",
    "facts_funnel_no_drain",
    "headroom_first_facts_layer",
    "headroom_payload_facts",
    "funnel_ref_index",
    "funnel_strip_punct",
    "funnel_word_vocab",
    "facts_polish_minimal",
]

ALL_EXPERIMENT_IDS = list(EXPERIMENTS.keys())
