"""Skrip visualisasi hasil evaluasi retrieval dan analisis keputusan pemilihan model."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ERROR_CSV_PATH, RESULTS_DIR, SUMMARY_CSV_PATH

CHARTS_DIR = RESULTS_DIR / "charts"


def load_csv(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_schema_comparison(rows: list, out_path: Path):
    """Grafik 1: Perbandingan metrik Recall@3, Recall@5, MRR, NDCG@5 per skema & metode."""
    schemas = ["pasal_only", "with_penjelasan", "structured_delik"]
    methods = [
        "BM25",
        "TFIDF_Ngram",
        "Dense_E5",
        "Hybrid_RRF",
        "BM25_ClusterBoost",
        "Hybrid_ClusterBoost",
    ]
    metrics = [
        ("recall_at_3", "Recall@3"),
        ("recall_at_5", "Recall@5"),
        ("mrr", "MRR"),
        ("ndcg_at_5", "NDCG@5"),
    ]

    lookup = {(r["schema_mode"], r["method"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(
        "Perbandingan Performa Model Retrieval Berdasarkan Skema Data (179 Pasal, 100 Kasus)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(methods))
    width = 0.25
    colors = ["#94a3b8", "#2563eb", "#0f766e"]

    for ax, (m_key, m_label) in zip(axes.flat, metrics):
        for i, schema in enumerate(schemas):
            vals = [float(lookup[(schema, meth)][m_key]) for meth in methods]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=schema, color=colors[i], edgecolor="white")
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90 if v < 0.88 else 0,
                )

        ax.set_title(m_label, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0.20, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_vs_latency(rows: list, out_path: Path):
    """Grafik 2: Trade-off Akurasi (Recall@5 & MRR) vs Latensi untuk pengambilan keputusan."""
    wp_rows = [r for r in rows if r["schema_mode"] == "with_penjelasan"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    fig.suptitle(
        "Analisis Pengambilan Keputusan: Akurasi vs Latensi (Skema with_penjelasan, GPU RTX 3050)",
        fontsize=13,
        fontweight="bold",
    )

    palette = {
        "BM25": "#64748b",
        "TFIDF_Ngram": "#f59e0b",
        "Dense_E5": "#ef4444",
        "Hybrid_RRF": "#8b5cf6",
        "BM25_ClusterBoost": "#0ea5e9",
        "Hybrid_ClusterBoost": "#10b981",
    }

    offsets = {
        "BM25": (8, -14),
        "BM25_ClusterBoost": (8, 8),
        "TFIDF_Ngram": (8, -14),
        "Dense_E5": (-10, 10),
        "Hybrid_RRF": (-8, -18),
        "Hybrid_ClusterBoost": (-8, 10),
    }

    for ax, y_key, y_title in [
        (ax1, "recall_at_5", "Recall@5"),
        (ax2, "mrr", "Mean Reciprocal Rank (MRR)"),
    ]:
        for r in wp_rows:
            meth = r["method"]
            lat = float(r["avg_latency_ms"])
            val = float(r[y_key])
            ax.scatter(lat, val, s=180, color=palette.get(meth, "#333"), edgecolors="black", zorder=3)
            dx, dy = offsets.get(meth, (6, 4))
            ha = "left" if dx >= 0 else "right"
            ax.annotate(
                f"{meth}\n({val:.4f}, {lat:.2f}ms)",
                (lat, val),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                ha=ha,
            )
        ax.set_xlabel("Rata-rata Latensi per Query (ms)", fontsize=10)
        ax.set_ylabel(y_title, fontsize=10)
        ax.set_title(f"{y_title} vs Latensi", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(0, 56)
        ax.set_ylim(0.65, 0.93)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(err_rows: list, total_cases: int, out_path: Path):
    """Grafik 3: Distribusi Keberhasilan Prediksi Top-5 per Skema (100 Kasus Uji)."""
    schemas = ["pasal_only", "with_penjelasan", "structured_delik"]
    perfect, partial, missed = [], [], []

    for s in schemas:
        s_errs = [r for r in err_rows if r["schema_mode"] == s]
        p_cnt = total_cases - len(s_errs)
        part_cnt = sum(1 for r in s_errs if float(r["recall5"]) > 0.0)
        miss_cnt = sum(1 for r in s_errs if float(r["recall5"]) == 0.0)
        perfect.append(p_cnt)
        partial.append(part_cnt)
        missed.append(miss_cnt)

    x = np.arange(len(schemas))
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    b1 = ax.bar(x, perfect, label="Tepat 100% di Top-5 (Recall@5 = 1.0)", color="#10b981")
    b2 = ax.bar(x, partial, bottom=perfect, label="Sebagian Pasal Ditemukan (0 < Recall@5 < 1)", color="#f59e0b")
    b3 = ax.bar(
        x,
        missed,
        bottom=np.array(perfect) + np.array(partial),
        label="Meleset di Top-5 (Recall@5 = 0.0)",
        color="#ef4444",
    )

    for i in range(len(schemas)):
        ax.text(x[i], perfect[i] / 2, f"{perfect[i]} kasus", ha="center", va="center", color="white", fontweight="bold")
        if partial[i] > 0:
            ax.text(x[i], perfect[i] + partial[i] / 2, f"{partial[i]}", ha="center", va="center", color="black", fontsize=9)
        if missed[i] > 0:
            ax.text(x[i], perfect[i] + partial[i] + missed[i] / 2, f"{missed[i]}", ha="center", va="center", color="white", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(schemas, fontsize=10, fontweight="bold")
    ax.set_ylabel("Jumlah Kasus Uji (Total = 100)", fontsize=10)
    ax.set_title("Distribusi Akurasi Hybrid_ClusterBoost pada 100 Kasus Uji", fontsize=12, fontweight="bold")
    ax.set_ylim(0, total_cases + 24)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = load_csv(SUMMARY_CSV_PATH)
    err_rows = load_csv(ERROR_CSV_PATH)
    total_cases = int(summary_rows[0]["num_cases"])

    p1 = CHARTS_DIR / "1_model_comparison_by_schema.png"
    p2 = CHARTS_DIR / "2_accuracy_vs_latency_decision.png"
    p3 = CHARTS_DIR / "3_per_case_accuracy_distribution.png"

    plot_schema_comparison(summary_rows, p1)
    plot_accuracy_vs_latency(summary_rows, p2)
    plot_error_distribution(err_rows, total_cases, p3)

    print("Grafik visualisasi berhasil dibuat:")
    print(f"- {p1}")
    print(f"- {p2}")
    print(f"- {p3}")


if __name__ == "__main__":
    main()
