"""Shared TF-IDF window anomaly detection (used by simpler_anomaly and combos)."""

from collections import defaultdict

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import LocalOutlierFactor

from log_guard.log_prep import clean_line, parse_elapsed_seconds


def bucket_lines_by_window(raw_lines: list[str], window_seconds: int) -> dict[int, list[str]]:
    """Assign lines to elapsed-time buckets; forward-fill bucket from last seen timestamp."""
    buckets: dict[int, list[str]] = defaultdict(list)
    current_bucket: int | None = None
    for line in raw_lines:
        elapsed = parse_elapsed_seconds(line)
        if elapsed is not None:
            current_bucket = int(elapsed // window_seconds)
        if current_bucket is None:
            continue
        buckets[current_bucket].append(clean_line(line))
    return dict(buckets)


def detect_window_anomalies(
    buckets: dict[int, list[str]],
    *,
    window_minutes: int,
    tfidf_max_features: int,
    ensemble_min_votes: int,
) -> tuple[pd.DataFrame, dict[int, list[str]], dict]:
    """Run ISO + LOF + PCA ensemble on window documents."""
    window_ids = sorted(buckets.keys())
    documents = ["\n".join(buckets[w]) for w in window_ids]
    metrics: dict = {"n_windows": len(documents)}

    if len(documents) < 3:
        logger.warning("Too few windows ({}) for anomaly detection", len(documents))
        return pd.DataFrame(), buckets, metrics

    vectorizer = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=(1, 2))
    X = vectorizer.fit_transform(documents).toarray()

    n_neighbors = min(5, len(documents) - 1)
    iso_anom = IsolationForest(contamination="auto", random_state=42).fit_predict(X) == -1
    lof_anom = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=False).fit_predict(X) == -1

    n_comp = min(10, len(documents) - 1, X.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    reduced = pca.fit_transform(X)
    recon_error = np.mean((X - pca.inverse_transform(reduced)) ** 2, axis=1)
    pca_anom = recon_error >= np.percentile(recon_error, 90)

    votes = iso_anom.astype(int) + lof_anom.astype(int) + pca_anom.astype(int)
    ensemble_anom = votes >= ensemble_min_votes

    rows = []
    for i, wid in enumerate(window_ids):
        rows.append(
            {
                "window_id": wid,
                "window_start_min": wid * window_minutes,
                "line_count": len(buckets[wid]),
                "iso_anomaly": bool(iso_anom[i]),
                "lof_anomaly": bool(lof_anom[i]),
                "pca_anomaly": bool(pca_anom[i]),
                "ensemble_anomaly": bool(ensemble_anom[i]),
                "pca_recon_error": float(recon_error[i]),
            }
        )
    df = pd.DataFrame(rows)
    metrics.update(
        {
            "iso_anomalies": int(iso_anom.sum()),
            "lof_anomalies": int(lof_anom.sum()),
            "pca_anomalies": int(pca_anom.sum()),
            "ensemble_anomalies": int(ensemble_anom.sum()),
        }
    )
    return df, buckets, metrics


def build_anomaly_payload(
    df: pd.DataFrame,
    buckets: dict[int, list[str]],
    *,
    window_minutes: int,
    max_lines_per_window: int = 50,
) -> str:
    """Format anomaly timeline + flagged window text for LLM input."""
    if df.empty:
        return "\n".join("\n".join(v) for v in buckets.values())

    window_ids = sorted(buckets.keys())
    ensemble = dict(zip(df["window_id"], df["ensemble_anomaly"]))

    parts = [
        "## Window Timeline (elapsed-time buckets)",
        "Time = Kaggle elapsed seconds at line start, bucketed into "
        f"{window_minutes}-minute windows. window_start_min = bucket_id * {window_minutes}.",
        df.to_string(index=False),
        "",
        "## Anomalous Windows (ensemble ≥2/3 detectors)",
    ]
    for wid in window_ids:
        if ensemble.get(wid):
            parts.append(f"### Window {wid} (start≈{wid * window_minutes} min elapsed)")
            parts.append("\n".join(buckets[wid][:max_lines_per_window]))

    parts.append("\n## Last 3 Windows (likely eval metrics)")
    for wid in window_ids[-3:]:
        parts.append(f"### Window {wid} (start≈{wid * window_minutes} min elapsed)")
        parts.append("\n".join(buckets[wid]))
    return "\n".join(parts)
