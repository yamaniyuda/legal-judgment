"""Skrip eksekusi cepat untuk menguji baseline BM25 pada semua skema data."""

import sys
import time
from pathlib import Path

# Pastikan root proyek berada di sys.path agar impor paket 'src' selalu valid
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import build_passages, load_data
from src.metrics import compute_metrics
from src.models import BM25Retriever


def main():
    corpus, cases = load_data()
    doc_ids = [item["id_pasal"] for item in corpus]

    for schema_mode in ["pasal_only", "with_penjelasan", "structured_delik"]:
        passages = build_passages(corpus, schema_mode)
        bm25 = BM25Retriever(passages)

        r3_list, r5_list, mrr_list, ndcg5_list, lat_list = [], [], [], [], []
        for case in cases:
            t0 = time.perf_counter()
            ranked_idx = bm25.rank(case["kronologi"])
            lat_list.append((time.perf_counter() - t0) * 1000)

            ranked_ids = [doc_ids[i] for i in ranked_idx]
            r3, r5, mrr, ndcg5 = compute_metrics(ranked_ids, case["ground_truth_pasal"])
            r3_list.append(r3)
            r5_list.append(r5)
            mrr_list.append(mrr)
            ndcg5_list.append(ndcg5)

        n = len(cases)
        print(f"=== BM25 ({schema_mode}) ===")
        print(f"Recall@3 : {sum(r3_list)/n:.4f}")
        print(f"Recall@5 : {sum(r5_list)/n:.4f}")
        print(f"MRR      : {sum(mrr_list)/n:.4f}")
        print(f"NDCG@5   : {sum(ndcg5_list)/n:.4f}")
        print(f"Latency  : {sum(lat_list)/n:.4f} ms/query\n")


if __name__ == "__main__":
    main()
