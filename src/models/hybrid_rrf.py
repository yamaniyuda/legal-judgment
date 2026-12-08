"""Implementasi penggabungan peringkat Hybrid menggunakan Reciprocal Rank Fusion (RRF)."""

from typing import Dict, List, Optional

import numpy as np

from src.config import RRF_K


class HybridRRFRetriever:
    """Menggabungkan beberapa daftar peringkat (sparse + dense) dengan RRF berbobot."""

    def __init__(
        self,
        num_docs: int,
        k: int = RRF_K,
        doc_clusters: Optional[List[str]] = None,
        cluster_weights: Optional[Dict[str, float]] = None,
    ):
        self.num_docs = num_docs
        self.k = k
        self.doc_clusters = doc_clusters
        self.cluster_weights = cluster_weights or {}

    def fuse(
        self,
        rankings: List[List[int]],
        weights: Optional[List[float]] = None,
        apply_cluster_boost: bool = False,
    ) -> List[int]:
        """Menghitung skor RRF gabungan dan mengembalikan indeks terurut."""
        if weights is None:
            weights = [1.0] * len(rankings)

        rrf_scores = np.zeros(self.num_docs, dtype=np.float64)
        for rank_list, w in zip(rankings, weights):
            for rank_pos, doc_idx in enumerate(rank_list, start=1):
                rrf_scores[doc_idx] += w / (self.k + rank_pos)

        # Terapkan bobot klaster hukum jika diaktifkan (memprioritaskan delik substantif)
        if apply_cluster_boost and self.doc_clusters is not None:
            for doc_idx, cluster in enumerate(self.doc_clusters):
                rrf_scores[doc_idx] *= self.cluster_weights.get(cluster, 1.0)

        return list(np.argsort(-rrf_scores))
