"""Backward-compatible re-export; implementation lives in ollama_mapreduce."""

from log_guard.experiments.ollama_mapreduce import run_llama_mapreduce_gemini

__all__ = ["run_llama_mapreduce_gemini"]
