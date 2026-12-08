"""Skrip evaluasi lengkap: membandingkan skema data, BM25, TF-IDF N-gram, Dense E5, dan Hybrid RRF."""

import csv
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config import (
    ARTIFACTS_DIR,
    E5_LOCAL_DIR,
    E5_MODEL_NAME,
    ERROR_CSV_PATH,
    RESULTS_DIR,
    RRF_K,
    SUMMARY_CSV_PATH,
)
from src.data_loader import build_passages, classify_pasal_cluster, load_data
from src.metrics import compute_metrics
from src.models import (
    BM25Retriever,
    DenseE5Retriever,
    HybridRRFRetriever,
    TFIDFRetriever,
)

# Bobot klaster hukum untuk memprioritaskan pasal delik substantif atas pasal sanksi/prosedural
CLUSTER_WEIGHTS = {
    "delik_substantif": 2.0,
    "sanksi_pidana": 0.4,
    "ketentuan_umum": 0.3,
}

SCHEMAS = ["pasal_only", "with_penjelasan", "structured_delik"]
METHODS = [
    "BM25",
    "TFIDF_Ngram",
    "Dense_E5",
    "Hybrid_RRF",
    "BM25_ClusterBoost",
    "Hybrid_ClusterBoost",
]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus, cases = load_data()
    doc_ids = [item["id_pasal"] for item in corpus]
    doc_clusters = [classify_pasal_cluster(item) for item in corpus]

    # Gunakan GPU (CUDA) secara otomatis jika tersedia, fallback ke CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_info = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Perangkat komputasi aktif: {device.upper()} ({gpu_info})")

    # Prioritaskan model lokal di folder models/dense/ jika sudah diunduh
    if E5_LOCAL_DIR.exists() and any(E5_LOCAL_DIR.iterdir()):
        print(f"Memuat model embedding E5 dari folder lokal: {E5_LOCAL_DIR} ...")
        e5_model = SentenceTransformer(str(E5_LOCAL_DIR), device=device, local_files_only=True)
    else:
        print(f"Model lokal belum ada, mengunduh {E5_MODEL_NAME} ke {E5_LOCAL_DIR} ...")
        from scripts.download_models import download_hf_model
        download_hf_model(E5_MODEL_NAME, E5_LOCAL_DIR)
        e5_model = SentenceTransformer(str(E5_LOCAL_DIR), device=device, local_files_only=True)

    hybrid_fuser = HybridRRFRetriever(
        num_docs=len(corpus),
        k=RRF_K,
        doc_clusters=doc_clusters,
        cluster_weights=CLUSTER_WEIGHTS,
    )

    summary_rows = []
    error_logs = []

    for schema_mode in SCHEMAS:
        passages = build_passages(corpus, schema_mode)

        t0 = time.perf_counter()
        bm25 = BM25Retriever(passages)
        bm25_idx_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        tfidf = TFIDFRetriever(passages)
        tfidf_idx_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        dense_e5 = DenseE5Retriever(e5_model, passages)
        e5_idx_ms = (time.perf_counter() - t0) * 1000

        # Simpan artefak indeks & embedding terstruktur ke folder models/artifacts/
        with open(ARTIFACTS_DIR / f"bm25_{schema_mode}.pkl", "wb") as f:
            pickle.dump(bm25, f)
        joblib.dump(tfidf, ARTIFACTS_DIR / f"tfidf_{schema_mode}.joblib")
        np.save(ARTIFACTS_DIR / f"e5_embeddings_{schema_mode}.npy", dense_e5.doc_embeddings)

        stats = {m: {"r3": [], "r5": [], "mrr": [], "ndcg5": [], "lat_ms": []} for m in METHODS}

        for case in cases:
            query = case["kronologi"]
            gt = case["ground_truth_pasal"]

            # 1. Sparse BM25
            t0 = time.perf_counter()
            idx_bm25 = bm25.rank(query)
            lat_bm25 = (time.perf_counter() - t0) * 1000

            # 2. Sparse/Subword TF-IDF (Word + Char N-gram)
            t0 = time.perf_counter()
            idx_tfidf = tfidf.rank(query)
            lat_tfidf = (time.perf_counter() - t0) * 1000

            # 3. Dense Semantic E5
            t0 = time.perf_counter()
            idx_e5 = dense_e5.rank(query)
            lat_e5 = (time.perf_counter() - t0) * 1000

            # 4. Hybrid RRF tanpa filter klaster
            t0 = time.perf_counter()
            idx_hybrid = hybrid_fuser.fuse(
                [idx_bm25, idx_tfidf, idx_e5],
                weights=[1.0, 1.2, 1.0],
                apply_cluster_boost=False,
            )
            lat_hybrid = lat_bm25 + lat_tfidf + lat_e5 + ((time.perf_counter() - t0) * 1000)

            # 5. BM25 + Cluster Boost
            t0 = time.perf_counter()
            idx_bm25_cb = hybrid_fuser.fuse([idx_bm25], weights=[1.0], apply_cluster_boost=True)
            lat_bm25_cb = lat_bm25 + ((time.perf_counter() - t0) * 1000)

            # 6. Hybrid RRF + Cluster Boost
            t0 = time.perf_counter()
            idx_hybrid_cb = hybrid_fuser.fuse(
                [idx_bm25, idx_tfidf, idx_e5],
                weights=[1.0, 1.2, 1.0],
                apply_cluster_boost=True,
            )
            lat_hybrid_cb = lat_bm25 + lat_tfidf + lat_e5 + ((time.perf_counter() - t0) * 1000)

            pred_map = {
                "BM25": ([doc_ids[i] for i in idx_bm25], lat_bm25),
                "TFIDF_Ngram": ([doc_ids[i] for i in idx_tfidf], lat_tfidf),
                "Dense_E5": ([doc_ids[i] for i in idx_e5], lat_e5),
                "Hybrid_RRF": ([doc_ids[i] for i in idx_hybrid], lat_hybrid),
                "BM25_ClusterBoost": ([doc_ids[i] for i in idx_bm25_cb], lat_bm25_cb),
                "Hybrid_ClusterBoost": ([doc_ids[i] for i in idx_hybrid_cb], lat_hybrid_cb),
            }

            for m_name, (r_ids, lat) in pred_map.items():
                r3, r5, mrr, ndcg5 = compute_metrics(r_ids, gt)
                stats[m_name]["r3"].append(r3)
                stats[m_name]["r5"].append(r5)
                stats[m_name]["mrr"].append(mrr)
                stats[m_name]["ndcg5"].append(ndcg5)
                stats[m_name]["lat_ms"].append(lat)

            best_ids = pred_map["Hybrid_ClusterBoost"][0]
            best_r5 = compute_metrics(best_ids, gt)[1]
            if best_r5 < 1.0:
                error_logs.append({
                    "schema_mode": schema_mode,
                    "case_id": case["case_id"],
                    "ground_truth": ",".join(gt),
                    "bm25_top5": ",".join(pred_map["BM25"][0][:5]),
                    "tfidf_top5": ",".join(pred_map["TFIDF_Ngram"][0][:5]),
                    "hybrid_cb_top5": ",".join(best_ids[:5]),
                    "recall5": round(best_r5, 4),
                })

        print(f"\n==========================================================================")
        print(f"SKEMA: {schema_mode} | Index: BM25={bm25_idx_ms:.1f}ms, TFIDF={tfidf_idx_ms:.1f}ms, E5={e5_idx_ms:.1f}ms")
        print(f"==========================================================================")
        print(f"{'Metode':<22} {'Recall@3':>9} {'Recall@5':>9} {'MRR':>8} {'NDCG@5':>8} {'Lat(ms)':>10}")

        for m_name in METHODS:
            st = stats[m_name]
            n = len(cases)
            avg_r3 = sum(st["r3"]) / n
            avg_r5 = sum(st["r5"]) / n
            avg_mrr = sum(st["mrr"]) / n
            avg_ndcg5 = sum(st["ndcg5"]) / n
            avg_lat = sum(st["lat_ms"]) / n

            print(f"{m_name:<22} {avg_r3:>9.4f} {avg_r5:>9.4f} {avg_mrr:>8.4f} {avg_ndcg5:>8.4f} {avg_lat:>10.2f}")
            summary_rows.append({
                "schema_mode": schema_mode,
                "method": m_name,
                "recall_at_3": round(avg_r3, 4),
                "recall_at_5": round(avg_r5, 4),
                "mrr": round(avg_mrr, 4),
                "ndcg_at_5": round(avg_ndcg5, 4),
                "avg_latency_ms": round(avg_lat, 2),
                "num_cases": len(cases),
                "num_passages": len(corpus),
            })

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "schema_mode", "method", "recall_at_3", "recall_at_5",
                "mrr", "ndcg_at_5", "avg_latency_ms", "num_cases", "num_passages",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(ERROR_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "schema_mode", "case_id", "ground_truth",
                "bm25_top5", "tfidf_top5", "hybrid_cb_top5", "recall5",
            ],
        )
        writer.writeheader()
        writer.writerows(error_logs)

    print(f"\nSelesai! File output tersimpan di:\n- {SUMMARY_CSV_PATH}\n- {ERROR_CSV_PATH}")


if __name__ == "__main__":
    main()
