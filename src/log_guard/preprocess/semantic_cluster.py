"""Semantic clustering for selecting representative log lines.

This is a deterministic-ish compression stage:
- Embed lines using TF-IDF (fast, local, no model calls)
- Cluster lines
- Select N centroid-nearest lines per cluster

Intended to replace "send everything" with a small, diverse evidence set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class SemanticClusterStats:
    input_lines: int
    output_lines: int
    n_clusters: int
    per_cluster: int


def select_centroids(
    lines: list[str],
    *,
    n_clusters: int = 32,
    per_cluster: int = 2,
    max_features: int = 5000,
    min_df: int = 1,
) -> tuple[list[str], SemanticClusterStats]:
    if not lines:
        return [], SemanticClusterStats(0, 0, n_clusters, per_cluster)

    n_clusters_eff = max(1, min(int(n_clusters), len(lines)))
    per_cluster_eff = max(1, int(per_cluster))

    vec = TfidfVectorizer(
        lowercase=True,
        max_features=max_features,
        min_df=min_df,
        token_pattern=r"(?u)\b\w+\b",
    )
    x = vec.fit_transform(lines)

    km = MiniBatchKMeans(
        n_clusters=n_clusters_eff,
        random_state=0,
        n_init="auto",
        max_iter=100,
        batch_size=256,
    )
    labels = km.fit_predict(x)

    out_idx: list[int] = []
    # Distance to centroid: smaller => more representative.
    # We use squared Euclidean distance in TF-IDF space.
    centers = km.cluster_centers_
    x_dense = x.toarray()
    for c in range(n_clusters_eff):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            continue
        diffs = x_dense[idx] - centers[c]
        d2 = np.einsum("ij,ij->i", diffs, diffs)
        order = idx[np.argsort(d2)]
        out_idx.extend(order[:per_cluster_eff].tolist())

    # Stable ordering by original line order; also de-dupe indices.
    uniq_sorted = sorted(set(out_idx))
    out = [lines[i] for i in uniq_sorted]
    return out, SemanticClusterStats(
        input_lines=len(lines),
        output_lines=len(out),
        n_clusters=n_clusters_eff,
        per_cluster=per_cluster_eff,
    )

