# Sistem Rekomendasi Pasal UU ITE Berbasis Hybrid Retrieval & Cluster-Aware Weighting

Proyek penelitian perbandingan skema representasi data (`pasal_only`, `with_penjelasan`, `structured_delik`) dan metode *retrieval* (`BM25`, `TFIDF_Ngram`, `Dense_E5`, `Hybrid_RRF`, `BM25_ClusterBoost`, `Hybrid_ClusterBoost`) untuk rekomendasi pasal hukum Indonesia.

## Struktur Folder
```text
legal-judgment/
├── data/
│   ├── pasal_corpus.json       # 179 entri korpus (91 UU ITE lengkap + 72 UU PDP lengkap + 16 KUHP terkait)
│   └── test_cases.json         # 100 kasus uji multi-label (kasus terkurasi + scraping Antara)
├── src/
│   ├── config.py               # Path dan hyperparameter terpusat
│   ├── data_loader.py          # Pemuatan JSON, klaster pasal, dan pembangun skema teks
│   ├── metrics.py              # Recall@3, Recall@5, MRR, NDCG@5
│   └── models/
│       ├── base.py             # Abstract BaseRetriever
│       ├── bm25_retriever.py   # Sparse Okapi BM25
│       ├── tfidf_retriever.py  # Word (1-2) + Char (3-5) N-gram TF-IDF
│       ├── dense_e5.py         # intfloat/multilingual-e5-base
│       └── hybrid_rrf.py       # Weighted Reciprocal Rank Fusion + Cluster Boost
├── scripts/
│   ├── download_models.py      # Unduh & simpan model HuggingFace ke folder models/
│   ├── plot_results.py         # Buat grafik visualisasi performa & pengambilan keputusan
│   ├── run_bm25.py             # Eksperimen cepat baseline BM25
│   └── run_experiments.py      # Benchmark lengkap 6 metode x 3 skema (GPU CUDA)
├── models/
│   ├── dense/
│   │   └── multilingual-e5-base/ # Bobot HuggingFace (safetensors + tokenizer)
│   └── artifacts/                # Artefak indeks tersimpan (bm25_*.pkl, tfidf_*.joblib, e5_*.npy)
├── results/
│   ├── hasil_evaluasi_retrieval.csv
│   ├── error_analysis_hybrid.csv
│   └── charts/                 # Grafik perbandingan model, akurasi vs latensi, distribusi kasus
└── paper/
    └── paper_penelitian.md     # Draf lengkap paper penelitian (IMRAD)
```

## Cara Menjalankan
```bash
python scripts/download_models.py   # Unduh model ke models/ (opsional, otomatis saat run_experiments)
python scripts/run_bm25.py
python scripts/run_experiments.py
```

## Ringkasan Hasil Terbaik (`with_penjelasan`, 179 Pasal, 100 Kasus, GPU RTX 3050)
- **`Hybrid_ClusterBoost`**: `Recall@3 = 0.8242`, `Recall@5 = 0.8725`, `MRR = 0.8261`, `NDCG@5 = 0.8055` (`48.90 ms/query`)
- **`BM25_ClusterBoost`**: `Recall@3 = 0.8092`, `Recall@5 = 0.8708`, `MRR = 0.8425`, `NDCG@5 = 0.8074` (`4.44 ms/query`)
