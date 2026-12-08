"""Metrik evaluasi sistem retrieval multi-label."""

import math
from typing import List, Tuple


def compute_metrics(ranked_ids: List[str], ground_truth: List[str]) -> Tuple[float, float, float, float]:
    """Menghitung Recall@3, Recall@5, MRR, dan NDCG@5 untuk satu kasus uji."""
    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0, 0.0, 0.0, 0.0

    # Proporsi pasal ground truth yang berhasil masuk Top-3 dan Top-5
    recall_3 = len(set(ranked_ids[:3]) & gt_set) / len(gt_set)
    recall_5 = len(set(ranked_ids[:5]) & gt_set) / len(gt_set)

    # Mean Reciprocal Rank: kebalikan posisi temuan relevan pertama
    mrr = 0.0
    for rank_pos, pid in enumerate(ranked_ids, start=1):
        if pid in gt_set:
            mrr = 1.0 / rank_pos
            break

    # Normalized Discounted Cumulative Gain pada Top-5 dengan relevansi biner
    dcg = 0.0
    for rank_pos, pid in enumerate(ranked_ids[:5], start=1):
        rel = 1.0 if pid in gt_set else 0.0
        dcg += rel / math.log2(rank_pos + 1)

    ideal_hits = min(len(gt_set), 5)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg_5 = dcg / idcg if idcg > 0 else 0.0

    return recall_3, recall_5, mrr, ndcg_5
