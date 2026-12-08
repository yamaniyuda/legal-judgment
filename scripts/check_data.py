"""Skrip audit kualitas data latih/validasi (train.jsonl, val.jsonl) dan deteksi kebocoran terhadap test_cases.json."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import CASES_PATH, CORPUS_PATH, DATA_DIR, RESULTS_DIR

TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
CHARTS_DIR = RESULTS_DIR / "charts"
SIMILARITY_THRESHOLD = 0.75


def load_jsonl(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def token_stats(texts: list) -> dict:
    lengths = np.array([len(t.split()) for t in texts], dtype=np.int32)
    return {
        "count": int(len(lengths)),
        "min": int(lengths.min()),
        "median": float(np.median(lengths)),
        "mean": float(lengths.mean()),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "lengths": lengths,
    }


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 1. Cek tumpang tindih case_id antara train dan val
    tr_cases = {r["case_id"]: r["query"] for r in train_rows}
    va_cases = {r["case_id"]: r["query"] for r in val_rows}
    overlap_cases = set(tr_cases) & set(va_cases)
    print(f"Case overlap train vs val: {len(overlap_cases)}")

    # 2. Cek duplikat persis (query, id_pasal) di internal train & val
    tr_pairs = [(r["query"].strip().lower(), r["id_pasal"]) for r in train_rows]
    va_pairs = [(r["query"].strip().lower(), r["id_pasal"]) for r in val_rows]
    print(f"Duplicate pairs in train: {len(tr_pairs) - len(set(tr_pairs))}")
    print(f"Duplicate pairs in val  : {len(va_pairs) - len(set(va_pairs))}")

    # 3. Cek duplikat & kemiripan tinggi (TF-IDF cosine >= 0.75) antara train/val dan test_cases
    all_tv_cases = list(tr_cases.items()) + list(va_cases.items())
    tv_queries = [q for _, q in all_tv_cases]
    test_queries = [c["kronologi"] for c in test_cases]

    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    mat_tv = vec.fit_transform(tv_queries)
    mat_test = vec.transform(test_queries)
    sims = cosine_similarity(mat_tv, mat_test)

    leaked_case_ids = set()
    high_sim_pairs = []
    for i, (cid, q) in enumerate(all_tv_cases):
        max_j = int(np.argmax(sims[i]))
        max_sim = float(sims[i, max_j])
        if max_sim >= SIMILARITY_THRESHOLD or q.strip().lower() == test_queries[max_j].strip().lower():
            leaked_case_ids.add(cid)
            high_sim_pairs.append((cid, test_cases[max_j]["case_id"], round(max_sim, 4)))

    print(f"High-similarity / leaked cases vs test (cos >= {SIMILARITY_THRESHOLD}): {len(leaked_case_ids)}")
    for item in high_sim_pairs:
        print("  LEAK:", item)

    # Buang kasus yang bocor saja tanpa mengubah data lain
    if leaked_case_ids:
        train_rows = [r for r in train_rows if r["case_id"] not in leaked_case_ids]
        val_rows = [r for r in val_rows if r["case_id"] not in leaked_case_ids]
        save_jsonl(TRAIN_PATH, train_rows)
        save_jsonl(VAL_PATH, val_rows)
        print(f"Removed {len(leaked_case_ids)} leaked cases from train/val.")

    # 4. Statistik distribusi pasal, jenis sumber, dan panjang token
    all_rows = train_rows + val_rows
    pasal_counts_tr = Counter(r["id_pasal"] for r in train_rows)
    pasal_counts_va = Counter(r["id_pasal"] for r in val_rows)
    jenis_counts_tr = Counter(r["jenis"] for r in train_rows)
    jenis_counts_va = Counter(r["jenis"] for r in val_rows)

    unique_tv_queries = list({r["case_id"]: r["query"] for r in all_rows}.values())
    q_stats = token_stats(unique_tv_queries)
    p_stats = token_stats([c["bunyi_pasal"] for c in corpus])

    print(f"\nFinal Train: {len({r['case_id'] for r in train_rows})} cases, {len(train_rows)} pairs")
    print(f"Final Val  : {len({r['case_id'] for r in val_rows})} cases, {len(val_rows)} pairs")
    print("Jenis Train:", dict(jenis_counts_tr))
    print("Jenis Val  :", dict(jenis_counts_va))
    print("Unique pasal covered:", len(set(pasal_counts_tr) | set(pasal_counts_va)))
    print("Query token stats (words):", {k: v for k, v in q_stats.items() if k != "lengths"})
    print("Pasal_only token stats (words):", {k: v for k, v in p_stats.items() if k != "lengths"})

    # 5. Grafik 1: Distribusi Pasal (Train vs Val)
    all_pids = sorted(set(pasal_counts_tr) | set(pasal_counts_va), key=lambda k: -(pasal_counts_tr[k] + pasal_counts_va[k]))
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    x = np.arange(len(all_pids))
    tr_v = [pasal_counts_tr[p] for p in all_pids]
    va_v = [pasal_counts_va[p] for p in all_pids]
    ax.bar(x, tr_v, label="Train", color="#2563eb")
    ax.bar(x, va_v, bottom=tr_v, label="Val", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(all_pids, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("Jumlah Pasangan (query, id_pasal)")
    ax.set_title(f"Distribusi Pasal pada Data Train & Val ({len(all_pids)} Pasal Tercakup)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_distribusi_pasal.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Grafik 2: Distribusi Jenis Sumber (Train vs Val)
    jenis_list = sorted(set(jenis_counts_tr) | set(jenis_counts_va))
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=150)
    x2 = np.arange(len(jenis_list))
    w = 0.35
    b1 = ax.bar(x2 - w / 2, [jenis_counts_tr[j] for j in jenis_list], w, label="Train", color="#2563eb")
    b2 = ax.bar(x2 + w / 2, [jenis_counts_va[j] for j in jenis_list], w, label="Val", color="#f59e0b")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1, str(int(h)), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x2)
    ax.set_xticklabels(jenis_list, fontsize=10, fontweight="bold")
    ax.set_ylabel("Jumlah Pasangan (query, id_pasal)")
    ax.set_title("Distribusi Jenis Sumber Data (Berita vs Sintetis)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_distribusi_sumber.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Grafik 3: Distribusi Panjang Token (Query vs pasal_only)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    ax1.hist(q_stats["lengths"], bins=15, color="#10b981", edgecolor="white")
    ax1.set_title(f"Panjang Token Query Train/Val (mean={q_stats['mean']:.1f}, max={q_stats['max']})")
    ax1.set_xlabel("Jumlah Kata")
    ax1.set_ylabel("Frekuensi Kasus")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.hist(p_stats["lengths"], bins=20, color="#6366f1", edgecolor="white")
    ax2.set_title(f"Panjang Token pasal_only (mean={p_stats['mean']:.1f}, max={p_stats['max']})")
    ax2.set_xlabel("Jumlah Kata")
    ax2.set_ylabel("Frekuensi Pasal")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_panjang_token.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3 charts in", CHARTS_DIR)


if __name__ == "__main__":
    main()
