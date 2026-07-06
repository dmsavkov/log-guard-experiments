"""Deterministic fact extraction with experiment-bound metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PASS_RATE = re.compile(
    r"pass_rate=([\d.]+).*?(?:pre_syntax=(\d+))?.*?(?:post_syntax=(\d+))?",
    re.IGNORECASE,
)
_SCRIPT_RUN = re.compile(r"===\s*scripts/run\.py\s+(\S+)", re.IGNORECASE)
_RESOLVED = re.compile(r"Resolved config for\s+(\S+)", re.IGNORECASE)
_PRELIMINARY_FLAG = re.compile(r'"preliminary"\s*:\s*(true|false)', re.IGNORECASE)
_PRELIMINARY_ARG = re.compile(r"--preliminary\b", re.IGNORECASE)
_SAVED_PRED = re.compile(r"Saved\s+(\d+)\s+predictions", re.IGNORECASE)
_EXPERIMENT_LINE = re.compile(
    r"(repair_\w+|parallel3|Phase \d+ Track [A-Z]:[^\n]+|code_eval)",
    re.IGNORECASE,
)
_CUDA = re.compile(r"(CUDA|XLA|cuFFT|GPU)", re.IGNORECASE)
_MODEL = re.compile(r"(Qwen[\w.-]+|unsloth|transformers)", re.IGNORECASE)


@dataclass(frozen=True)
class MetricFact:
    experiment: str
    pass_rate: str
    pre_syntax: str | None
    post_syntax: str | None
    n_predictions: str | None
    preliminary: str | None
    evidence: str


@dataclass(frozen=True)
class FactsExtracted:
    metrics: list[MetricFact]
    experiments: list[str]
    environment: list[str]
    yaml_text: str
    # Back-compat fields used by older runners.
    pass_rates: list[dict[str, str]]


def _nearby_saved_predictions(lines: list[str], idx: int, *, window: int = 4) -> str | None:
    for j in range(idx, min(len(lines), idx + window + 1)):
        m = _SAVED_PRED.search(lines[j])
        if m:
            return m.group(1)
    for j in range(max(0, idx - window), idx):
        m = _SAVED_PRED.search(lines[j])
        if m:
            return m.group(1)
    return None


def extract_facts(lines: list[str]) -> FactsExtracted:
    metrics: list[MetricFact] = []
    experiments: list[str] = []
    environment: list[str] = []
    seen_exp: set[str] = set()
    seen_env: set[str] = set()

    current_exp = ""
    current_prelim: str | None = None

    for i, line in enumerate(lines):
        sr = _SCRIPT_RUN.search(line)
        if sr:
            current_exp = sr.group(1).rstrip(":")
            if _PRELIMINARY_ARG.search(line):
                current_prelim = "true"
            else:
                current_prelim = None
        rm = _RESOLVED.search(line)
        if rm:
            current_exp = rm.group(1).rstrip(":")

        pm = _PRELIMINARY_FLAG.search(line)
        if pm:
            current_prelim = pm.group(1).lower()

        pr = _PASS_RATE.search(line)
        if pr:
            n_pred = _nearby_saved_predictions(lines, i)
            metrics.append(
                MetricFact(
                    experiment=current_exp or "unknown",
                    pass_rate=pr.group(1),
                    pre_syntax=pr.group(2),
                    post_syntax=pr.group(3),
                    n_predictions=n_pred,
                    preliminary=current_prelim,
                    evidence=line.strip()[:240],
                )
            )

        for m in _EXPERIMENT_LINE.finditer(line):
            val = m.group(1).strip()
            if val not in seen_exp:
                seen_exp.add(val)
                experiments.append(val)

        if _CUDA.search(line) or _MODEL.search(line):
            snippet = line.strip()[:200]
            if snippet not in seen_env:
                seen_env.add(snippet)
                environment.append(snippet)

    yaml_lines = ["facts:"]
    yaml_lines.append("  metrics:")
    for m in metrics:
        yaml_lines.append(f"    - experiment: {m.experiment}")
        yaml_lines.append(f"      pass_rate: {m.pass_rate}")
        if m.pre_syntax is not None:
            yaml_lines.append(f"      pre_syntax: {m.pre_syntax}")
        if m.post_syntax is not None:
            yaml_lines.append(f"      post_syntax: {m.post_syntax}")
        if m.n_predictions is not None:
            yaml_lines.append(f"      n_predictions: {m.n_predictions}")
        if m.preliminary is not None:
            yaml_lines.append(f"      preliminary: {m.preliminary}")
    yaml_lines.append("  experiments:")
    for exp in experiments:
        yaml_lines.append(f"    - {exp}")
    yaml_lines.append("  environment:")
    for env in environment[:12]:
        yaml_lines.append(f"    - {env!r}")

    pass_rates = [
        {
            "pass_rate": m.pass_rate,
            **({"pre_syntax": m.pre_syntax} if m.pre_syntax is not None else {}),
            **({"post_syntax": m.post_syntax} if m.post_syntax is not None else {}),
            **({"experiment": m.experiment} if m.experiment else {}),
        }
        for m in metrics
    ]

    return FactsExtracted(
        metrics=metrics,
        experiments=experiments,
        environment=environment,
        yaml_text="\n".join(yaml_lines),
        pass_rates=pass_rates,
    )
