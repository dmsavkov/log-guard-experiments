import json
from collections import Counter

import numpy as np
import pandas as pd
import umap
from fastembed import TextEmbedding
from loguru import logger
from sklearn.cluster import HDBSCAN

from log_guard.experiments.common import _build_config, _distill_and_judge
from log_guard.experiments.drain import build_drain_payload, mine_drain, save_drain_artifacts
from log_guard.log_prep import clean_log_content, load_raw_log, strip_kaggle_header
from log_guard.session import DATA_RAW, ExperimentSession


def _cluster_rows(clusters: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for cid, info in clusters.items():
        text = info["template"] + " | " + " | ".join(info["samples"][:3])
        rows.append({"drain_cluster_id": cid, "text": text, "line_count": info["count"]})
    return pd.DataFrame(rows)


def run_drain_hdbscan(
    exp_cfg: dict,
    *,
    preliminary: bool = False,
    dry_run: bool = False,
) -> ExperimentSession:
    exp_id = "drain_hdbscan"
    session = ExperimentSession(exp_id, _build_config(exp_id, exp_cfg, preliminary))

    raw = DATA_RAW.read_text(encoding="utf-8", errors="ignore")
    raw = strip_kaggle_header(raw)
    cleaned = clean_log_content(raw)
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if preliminary:
        lines = lines[:150]

    _, clusters = mine_drain(lines, exp_cfg)
    save_drain_artifacts(session, clusters)
    df = _cluster_rows(clusters)

    if len(df) < 2:
        logger.warning("Too few drain clusters for HDBSCAN; using frequency-only payload")
        payload = build_drain_payload(lines, clusters, top_n=exp_cfg["drain_top_n"], manifest_lines=30)
        _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
        return session

    embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embeddings = np.array(list(embedder.embed(df["text"].tolist())))

    n_components = min(exp_cfg["umap_dims"], len(df) - 1, embeddings.shape[1])
    reducer = umap.UMAP(n_components=n_components, random_state=42)
    reduced = reducer.fit_transform(embeddings)

    min_cluster = min(exp_cfg["hdbscan_min_cluster_size"], max(2, len(df) // 5))
    clusterer = HDBSCAN(min_cluster_size=min_cluster, copy=True)
    labels = clusterer.fit_predict(reduced)
    df["hdbscan_cluster"] = labels

    label_counts = Counter(labels)
    noise_fraction = label_counts.get(-1, 0) / len(df)
    non_noise = [lbl for lbl in label_counts if lbl != -1]
    cluster_sizes = [label_counts[lbl] for lbl in non_noise]

    hdbscan_metrics = {
        "n_drain_clusters": len(df),
        "n_hdbscan_clusters": len(non_noise),
        "noise_fraction": round(noise_fraction, 4),
        "smallest_cluster_size": min(cluster_sizes) if cluster_sizes else 0,
        "largest_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
        "cluster_size_distribution": {str(k): int(v) for k, v in label_counts.items()},
    }
    session.record_phase("hdbscan", hdbscan_metrics)
    df.to_csv(session.intermediate_dir / "drain_hdbscan_clusters.csv", index=False)

    # Main texts: largest non-noise HDBSCAN clusters
    parts = ["## Main Cluster Representatives"]
    samples_per = exp_cfg["samples_per_cluster"]
    for lbl in sorted(non_noise, key=lambda x: -label_counts[x]):
        subset = df[df["hdbscan_cluster"] == lbl].sort_values("line_count", ascending=False)
        parts.append(f"### HDBSCAN cluster {lbl} (size={label_counts[lbl]})")
        for _, row in subset.head(samples_per).iterrows():
            parts.append(row["text"])

    # Anomaly appendix: noise + tiny clusters
    appendix_lines: list[str] = []
    cap = exp_cfg["anomaly_appendix_cap"]
    noise_rows = df[df["hdbscan_cluster"] == -1]
    for _, row in noise_rows.head(cap // 2).iterrows():
        appendix_lines.append(f"[noise] {row['text']}")
    for lbl in non_noise:
        if label_counts[lbl] <= 3:
            for _, row in df[df["hdbscan_cluster"] == lbl].iterrows():
                appendix_lines.append(f"[small cluster {lbl}] {row['text']}")
    parts.append("\n## Anomaly Appendix")
    parts.extend(appendix_lines[:cap])

    errors_section = build_drain_payload(lines, clusters, top_n=5, manifest_lines=10)
    payload = "\n".join(parts) + "\n\n" + errors_section
    logger.info("drain_hdbscan payload: {} chars", len(payload))
    _distill_and_judge(session, exp_cfg=exp_cfg, user_payload=payload, preliminary=preliminary, dry_run=dry_run)
    return session
