"""Skrip audit kualitas data latih/validasi (format multi-label), tokenizer E5, dan deteksi kebocoran."""

import json
import random
import re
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
from transformers import AutoTokenizer

from src.config import CASES_PATH, CORPUS_PATH, DATA_DIR, E5_LOCAL_DIR, RESULTS_DIR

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


def extract_entities(text: str) -> dict:
    """Ekstrak petunjuk entitas (nominal Rp, tahun/tanggal, dan nama/lokasi kapital) untuk deteksi perkara sama."""
    nominals = set(re.findall(r"rp\s*[\d.,]+(?:\s*(?:juta|miliar|ribu))?", text, re.I))
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    # Kata berawalan huruf kapital di luar awal kalimat sederhana (kandidat nama pelaku/lokasi/instansi)
    caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", text)) - {
        "Jakarta", "Indonesia", "Antara", "Polri", "Polda", "Polres", "Terdakwa", "Pelaku",
        "Tersangka", "Korban", "Majelis", "Hakim", "Pengadilan", "Negeri", "Setelah", "Karena",
        "Dalam", "Berdasarkan", "Menurut", "Sebanyak", "Seorang", "Namun", "Bahwa", "Pasal",
    }
    return {"nominals": nominals, "years": years, "caps": caps}


def e5_token_stats(texts: list, tokenizer) -> dict:
    lengths = np.array(
        [len(tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts],
        dtype=np.int32,
    )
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

    # 1. Validasi split per perkara_id & duplikat internal
    tr_ids = {r["case_id"] for r in train_rows}
    va_ids = {r["case_id"] for r in val_rows}
    tr_prk = {r["perkara_id"] for r in train_rows if "perkara_id" in r}
    va_prk = {r["perkara_id"] for r in val_rows if "perkara_id" in r}
    print(f"Case overlap train vs val   : {len(tr_ids & va_ids)}")
    print(f"Perkara overlap train vs val: {len(tr_prk & va_prk)}")
    print(f"Val jenis counts: {dict(Counter(r['jenis'] for r in val_rows))}")

    tr_q = [r["query"].strip().lower() for r in train_rows]
    va_q = [r["query"].strip().lower() for r in val_rows]
    print(f"Duplicate queries in train: {len(tr_q) - len(set(tr_q))}")
    print(f"Duplicate queries in val  : {len(va_q) - len(set(va_q))}")

    # 2. Cek kemiripan & petunjuk perkara sama (pelaku/lokasi/nominal/tanggal) vs test_cases.json
    tv_rows = [("train", r) for r in train_rows] + [("val", r) for r in val_rows]
    tv_queries = [r["query"] for _, r in tv_rows]
    test_queries = [c["kronologi"] for c in test_cases]

    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    mat_tv = vec.fit_transform(tv_queries)
    mat_test = vec.transform(test_queries)
    sims = cosine_similarity(mat_tv, mat_test)

    tv_ents = [extract_entities(q) for q in tv_queries]
    test_ents = [extract_entities(q) for q in test_queries]

    pair_scores = []
    leaked_cids = set()
    for i, (split_name, r) in enumerate(tv_rows):
        best_j = int(np.argmax(sims[i]))
        best_sim = float(sims[i, best_j])
        shared_caps = sorted(tv_ents[i]["caps"] & test_ents[best_j]["caps"])
        shared_nom = sorted(tv_ents[i]["nominals"] & test_ents[best_j]["nominals"])
        shared_yr = sorted(tv_ents[i]["years"] & test_ents[best_j]["years"])

        if best_sim >= SIMILARITY_THRESHOLD or r["query"].strip().lower() == test_queries[best_j].strip().lower():
            leaked_cids.add(r["case_id"])

        pair_scores.append({
            "sim": best_sim,
            "split": split_name,
            "tv_id": r["case_id"],
            "tv_jenis": r["jenis"],
            "test_id": test_cases[best_j]["case_id"],
            "shared_caps": shared_caps[:5],
            "shared_nom": shared_nom[:3],
            "shared_yr": shared_yr[:3],
            "tv_q": r["query"],
            "test_q": test_queries[best_j],
        })

    pair_scores.sort(key=lambda x: x["sim"], reverse=True)
    print(f"\nLeaked cases (cos >= {SIMILARITY_THRESHOLD}): {len(leaked_cids)}")
    if leaked_cids:
        train_rows = [r for r in train_rows if r["case_id"] not in leaked_cids]
        val_rows = [r for r in val_rows if r["case_id"] not in leaked_cids]
        save_jsonl(TRAIN_PATH, train_rows)
        save_jsonl(VAL_PATH, val_rows)
        print(f"Removed {len(leaked_cids)} leaked cases.")

    print("\n=== TOP 10 PASANGAN PALING MIRIP (TRAIN/VAL vs TEST) UNTUK PEMERIKSAAN MANUAL ===")
    for rank, p in enumerate(pair_scores[:10], start=1):
        print(
            f"[{rank:>2}] sim={p['sim']:.4f} | {p['split']}:{p['tv_id']} ({p['tv_jenis']}) <-> {p['test_id']} "
            f"| entitas_sama: nama/lokasi={p['shared_caps']}, nominal={p['shared_nom']}, tahun={p['shared_yr']}"
        )
        print(f"     TV  : {p['tv_q'][:150]}...")
        print(f"     TEST: {p['test_q'][:150]}...")

    # 3. Hitung panjang token menggunakan tokenizer E5 asli
    tokenizer = AutoTokenizer.from_pretrained(str(E5_LOCAL_DIR), local_files_only=True)
    q_e5_stats = e5_token_stats([f"query: {r['query']}" for r in train_rows + val_rows], tokenizer)
    p_e5_stats = e5_token_stats([f"passage: {c['bunyi_pasal']}" for c in corpus], tokenizer)

    over_512 = [
        (c["id_pasal"], int(l))
        for c, l in zip(corpus, p_e5_stats["lengths"])
        if l > 512
    ]

    print(f"\nFinal Train: {len(train_rows)} cases ({sum(len(r['id_pasal']) for r in train_rows)} total label links)")
    print(f"Final Val  : {len(val_rows)} cases ({sum(len(r['id_pasal']) for r in val_rows)} total label links)")
    print("Jenis Train:", dict(Counter(r["jenis"] for r in train_rows)))
    print("Jenis Val  :", dict(Counter(r["jenis"] for r in val_rows)))

    print("\nE5 Tokenizer length (query):", {k: v for k, v in q_e5_stats.items() if k != "lengths"})
    print("E5 Tokenizer length (pasal_only):", {k: v for k, v in p_e5_stats.items() if k != "lengths"})
    print(f"Pasal_only > 512 E5 tokens ({len(over_512)} pasal): {over_512}")

    # 4. Distribusi pasal & sumber
    pasal_tr = Counter(pid for r in train_rows for pid in r["id_pasal"])
    pasal_va = Counter(pid for r in val_rows for pid in r["id_pasal"])
    all_pids = sorted(set(pasal_tr) | set(pasal_va), key=lambda k: -(pasal_tr[k] + pasal_va[k]))
    print(f"Unique pasal covered in train/val: {len(all_pids)}")

    # Grafik 1: Distribusi Pasal
    fig, ax = plt.subplots(figsize=(15, 6), dpi=150)
    x = np.arange(len(all_pids))
    tr_v = [pasal_tr[p] for p in all_pids]
    va_v = [pasal_va[p] for p in all_pids]
    ax.bar(x, tr_v, label="Train", color="#2563eb")
    ax.bar(x, va_v, bottom=tr_v, label="Val (Real Only)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(all_pids, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Jumlah Kemunculan Label")
    ax.set_title(f"Distribusi Pasal pada Train & Val ({len(all_pids)} Pasal Tercakup)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_distribusi_pasal.png", bbox_inches="tight")
    plt.close(fig)

    # Grafik 2: Distribusi Jenis Sumber
    jenis_tr = Counter(r["jenis"] for r in train_rows)
    jenis_va = Counter(r["jenis"] for r in val_rows)
    jenis_list = sorted(set(jenis_tr) | set(jenis_va))
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=150)
    x2 = np.arange(len(jenis_list))
    w = 0.35
    b1 = ax.bar(x2 - w / 2, [jenis_tr[j] for j in jenis_list], w, label="Train", color="#2563eb")
    b2 = ax.bar(x2 + w / 2, [jenis_va[j] for j in jenis_list], w, label="Val", color="#f59e0b")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1, str(int(h)), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x2)
    ax.set_xticklabels(jenis_list, fontsize=10, fontweight="bold")
    ax.set_ylabel("Jumlah Kasus")
    ax.set_title("Distribusi Jenis Sumber Data (Train vs Val)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_distribusi_sumber.png", bbox_inches="tight")
    plt.close(fig)

    # Grafik 3: Distribusi Panjang Token E5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    ax1.hist(q_e5_stats["lengths"], bins=18, color="#10b981", edgecolor="white")
    ax1.set_title(f"Panjang Token E5 Query (mean={q_e5_stats['mean']:.1f}, max={q_e5_stats['max']})")
    ax1.set_xlabel("Jumlah Token E5")
    ax1.set_ylabel("Frekuensi Kasus")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.hist(p_e5_stats["lengths"], bins=22, color="#6366f1", edgecolor="white")
    ax2.axvline(512, color="#ef4444", linestyle="--", linewidth=1.5, label="Batas 512 token")
    ax2.set_title(f"Panjang Token E5 pasal_only (mean={p_e5_stats['mean']:.1f}, max={p_e5_stats['max']})")
    ax2.set_xlabel("Jumlah Token E5")
    ax2.set_ylabel("Frekuensi Pasal")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "data_panjang_token.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Tampilkan 15 contoh acak dari train.jsonl beserta labelnya
    rng = random.Random(42)
    sample15 = rng.sample(train_rows, min(15, len(train_rows)))
    print("\n=== 15 CONTOH ACAK DARI TRAIN.JSONL BESERTA LABELNYA ===")
    for s in sample15:
        flag = " [perlu_cek=True]" if s.get("perlu_cek") else ""
        print(f"- {s['case_id']} ({s['jenis']}{flag}) | id_pasal={s['id_pasal']} | sumber={s['sumber']}")
        print(f"  query: {s['query']}")


if __name__ == "__main__":
    main()
