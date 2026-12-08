"""Skrip fine-tuning intfloat/multilingual-e5-base (Smoke Test, 5-Fold CV per perkara_id, & 3-Seed Final)."""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.config import CASES_PATH, CORPUS_PATH, DATA_DIR, E5_LOCAL_DIR, E5_MODEL_NAME, MODELS_DIR, RESULTS_DIR, RRF_K
from src.data_loader import build_passages, load_data
from src.metrics import compute_metrics
from src.models import BM25Retriever, DenseE5Retriever, HybridRRFRetriever, TFIDFRetriever
from src.models.e5_trainer_utils import masked_in_batch_infonce_loss

DATASET_PATH = DATA_DIR / "dataset_finetune.jsonl"
CHARTS_DIR = RESULTS_DIR / "charts"
MAX_LENGTH = 256
BATCH_SIZE = 8
GRAD_ACCUM = 2
LR = 2e-5
TEMPERATURE = 0.05
SEEDS = [42, 123, 2026]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_finetune_dataset() -> list:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_pairs(rows: list, pasal_map: dict) -> list:
    """Memecah tiap kasus menjadi pasangan (case_id, q_text, p_text, all_pos_set, pid)."""
    pairs = []
    for r in rows:
        q_text = f"query: {r['query']}"
        pos_set = set(r["id_pasal"])
        for pid in r["id_pasal"]:
            if pid in pasal_map:
                pairs.append((r["case_id"], q_text, f"passage: {pasal_map[pid]}", pos_set, pid))
    return pairs


def mean_pool_and_norm(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return F.normalize(summed / counts, p=2, dim=1)


@torch.no_grad()
def encode_texts(model, tokenizer, texts: list, device: str, batch_size: int = 32, max_length: int = MAX_LENGTH) -> np.ndarray:
    model.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(**enc)
            vec = mean_pool_and_norm(out.last_hidden_state, enc["attention_mask"])
        embs.append(vec.cpu().numpy())
    return np.vstack(embs)


@torch.no_grad()
def rank_cases_dense(
    model,
    tokenizer,
    cases: list,
    passages_prefixed: list,
    device: str,
    max_length: int = MAX_LENGTH,
) -> list[list[int]]:
    doc_embs = encode_texts(model, tokenizer, passages_prefixed, device, max_length=max_length)
    q_texts = [f"query: {c['query'] if 'query' in c else c['kronologi']}" for c in cases]
    q_embs = encode_texts(model, tokenizer, q_texts, device, max_length=max_length)
    sims = np.dot(q_embs, doc_embs.T)
    return [list(np.argsort(-sims[idx])) for idx in range(len(cases))]


def score_rankings(rankings: list[list[int]], cases: list, doc_ids: list) -> dict:
    r3_l, r5_l, mrr_l, ndcg_l = [], [], [], []
    for idx, c in enumerate(cases):
        gt = c["id_pasal"] if "id_pasal" in c else c["ground_truth_pasal"]
        ranked_ids = [doc_ids[i] for i in rankings[idx]]
        r3, r5, mrr, ndcg5 = compute_metrics(ranked_ids, gt)
        r3_l.append(r3)
        r5_l.append(r5)
        mrr_l.append(mrr)
        ndcg_l.append(ndcg5)
    n = len(cases)
    return {
        "recall_at_3": sum(r3_l) / n,
        "recall_at_5": sum(r5_l) / n,
        "mrr": sum(mrr_l) / n,
        "ndcg_at_5": sum(ndcg_l) / n,
    }


@torch.no_grad()
def evaluate_cases(
    model,
    tokenizer,
    cases: list,
    doc_ids: list,
    passages_prefixed: list,
    device: str,
    max_length: int = MAX_LENGTH,
) -> dict:
    rankings = rank_cases_dense(model, tokenizer, cases, passages_prefixed, device, max_length=max_length)
    return score_rankings(rankings, cases, doc_ids)


def make_5_folds_per_perkara(rows: list, seed: int = 42) -> list:
    """Membagi kasus berita menjadi 5 fold per perkara_id; sintetis hanya di train."""
    berita = [r for r in rows if r["jenis"] == "berita"]
    sintetis = [r for r in rows if r["jenis"] == "sintetis"]

    prk_map = {}
    for r in berita:
        prk_map.setdefault(r["perkara_id"], []).append(r)

    prk_ids = list(prk_map.keys())
    random.Random(seed).shuffle(prk_ids)
    folds_prk = [prk_ids[i::5] for i in range(5)]

    folds = []
    for f_idx in range(5):
        val_prk = set(folds_prk[f_idx])
        val_rows = [r for pid in val_prk for r in prk_map[pid]]
        tr_rows = [r for pid in prk_ids if pid not in val_prk for r in prk_map[pid]] + sintetis
        folds.append((tr_rows, val_rows))
    return folds


def resolve_base_e5_source() -> tuple[str, bool]:
    """Gunakan direktori lokal jika tersedia, jika tidak unduh dari Hugging Face Hub."""
    if E5_LOCAL_DIR.exists():
        return str(E5_LOCAL_DIR), True
    return E5_MODEL_NAME, False


def train_one_run(
    train_rows: list,
    val_rows: list,
    pasal_map: dict,
    doc_ids: list,
    passages_prefixed: list,
    epochs: int,
    seed: int,
    device: str,
    save_dir: Path = None,
    batch_size: int = BATCH_SIZE,
    grad_accum: int = GRAD_ACCUM,
    max_length: int = MAX_LENGTH,
    unfreeze_embeddings: bool = False,
):
    set_seed(seed)
    model_source, local_only = resolve_base_e5_source()
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    model = AutoModel.from_pretrained(model_source, local_files_only=local_only, use_kernels=False).to(device)
    if not unfreeze_embeddings:
        # Bekukan tabel embedding kosakata (192M param) agar AdamW muat di VRAM 4GB tanpa swap RAM
        for param in model.embeddings.parameters():
            param.requires_grad = False

    pairs = build_pairs(train_rows, pasal_map)
    rng = random.Random(seed)
    total_steps = max(1, (len(pairs) // (batch_size * grad_accum)) * epochs)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(pairs)
        ep_loss = 0.0
        steps = 0
        optimizer.zero_grad()

        for step_idx, start in enumerate(range(0, len(pairs), batch_size)):
            batch = pairs[start : start + batch_size]
            q_texts = [b[1] for b in batch]
            p_texts = [b[2] for b in batch]
            pos_sets = [b[3] for b in batch]
            pids = [b[4] for b in batch]

            enc_q = tokenizer(q_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            enc_p = tokenizer(p_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                q_emb = mean_pool_and_norm(model(**enc_q).last_hidden_state, enc_q["attention_mask"])
                p_emb = mean_pool_and_norm(model(**enc_p).last_hidden_state, enc_p["attention_mask"])
                loss = masked_in_batch_infonce_loss(q_emb, p_emb, pids, pos_sets, temperature=TEMPERATURE)
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * grad_accum
            steps += 1

            if (step_idx + 1) % grad_accum == 0 or (start + batch_size >= len(pairs)):
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

        avg_loss = ep_loss / max(1, steps)
        val_m = evaluate_cases(model, tokenizer, val_rows, doc_ids, passages_prefixed, device, max_length=max_length) if val_rows else {}
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), **val_m, "peak_vram_mb": round(peak_mb, 1)})

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

    return model, tokenizer, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "cv", "final"], required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--full-gpu", action="store_true", help="Gunakan seluruh parameter + batch lebih besar (cocok untuk Colab T4 15GB VRAM)")
    args = parser.parse_args()

    batch_size = 16 if args.full_gpu else BATCH_SIZE
    grad_accum = 1 if args.full_gpu else GRAD_ACCUM
    max_length = 384 if args.full_gpu else MAX_LENGTH
    unfreeze_embeddings = bool(args.full_gpu)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) | full_gpu={args.full_gpu} (bs={batch_size}, max_len={max_length}, unfreeze_emb={unfreeze_embeddings})")

    corpus, test_cases = load_data()
    doc_ids = [c["id_pasal"] for c in corpus]
    pasal_only_texts = build_passages(corpus, "pasal_only")
    pasal_map = dict(zip(doc_ids, pasal_only_texts))
    passages_prefixed = [f"passage: {t}" for t in pasal_only_texts]

    all_rows = load_finetune_dataset()
    folds = make_5_folds_per_perkara(all_rows, seed=42)

    if args.mode == "smoke":
        tr_rows, va_rows = folds[0]
        print(f"Smoke test Fold 1 (1 epoch): train={len(tr_rows)}, val={len(va_rows)}")
        _, _, hist = train_one_run(
            tr_rows, va_rows, pasal_map, doc_ids, passages_prefixed,
            epochs=1, seed=42, device=device,
            batch_size=batch_size, grad_accum=grad_accum,
            max_length=max_length, unfreeze_embeddings=unfreeze_embeddings,
        )
        print("Smoke test OK! Result:", hist[0])
        return

    if args.mode == "cv":
        cv_logs = []
        for f_idx, (tr_rows, va_rows) in enumerate(folds, start=1):
            print(f"\n--- Fold {f_idx}/5 (train={len(tr_rows)}, val={len(va_rows)}) ---")
            mod, _, hist = train_one_run(
                tr_rows, va_rows, pasal_map, doc_ids, passages_prefixed,
                epochs=args.epochs, seed=42, device=device,
                batch_size=batch_size, grad_accum=grad_accum,
                max_length=max_length, unfreeze_embeddings=unfreeze_embeddings,
            )
            del mod
            if device == "cuda":
                torch.cuda.empty_cache()
            for h in hist:
                row = {"fold": f_idx, **h}
                cv_logs.append(row)
                print(f"  Ep {h['epoch']} | loss={h['train_loss']:.4f} | val_R@5={h['recall_at_5']:.4f} | val_MRR={h['mrr']:.4f} | VRAM={h['peak_vram_mb']}MB", flush=True)

        cv_csv = RESULTS_DIR / "cv_e5_history.csv"
        with open(cv_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["fold", "epoch", "train_loss", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_5", "peak_vram_mb"])
            writer.writeheader()
            writer.writerows(cv_logs)

        print("\n=== RATA-RATA 5-FOLD CV PER EPOCH ===")
        ep_summary = []
        for ep in range(1, args.epochs + 1):
            sub = [r for r in cv_logs if r["epoch"] == ep]
            avg_loss = sum(r["train_loss"] for r in sub) / 5
            avg_r3 = sum(r["recall_at_3"] for r in sub) / 5
            avg_r5 = sum(r["recall_at_5"] for r in sub) / 5
            avg_mrr = sum(r["mrr"] for r in sub) / 5
            ep_summary.append((ep, avg_loss, avg_r3, avg_r5, avg_mrr))
            print(f"Epoch {ep}: loss={avg_loss:.4f} | R@3={avg_r3:.4f} | R@5={avg_r5:.4f} | MRR={avg_mrr:.4f}")

        # Plot kurva 5-fold CV
        eps = [x[0] for x in ep_summary]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
        ax1.plot(eps, [x[1] for x in ep_summary], marker="o", color="#ef4444", label="Train Loss")
        ax1.set_title("Rata-rata Train Loss (5-Fold CV)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("InfoNCE Loss")
        ax1.grid(True, linestyle="--", alpha=0.4)

        ax2.plot(eps, [x[2] for x in ep_summary], marker="s", color="#2563eb", label="Val Recall@3")
        ax2.plot(eps, [x[3] for x in ep_summary], marker="o", color="#10b981", label="Val Recall@5")
        ax2.plot(eps, [x[4] for x in ep_summary], marker="^", color="#f59e0b", label="Val MRR")
        ax2.set_title("Rata-rata Performa Validasi (5-Fold CV)")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Skor")
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "finetune_cv_curve.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved CV log & chart to {cv_csv} and {CHARTS_DIR / 'finetune_cv_curve.png'}")
        return

    if args.mode == "final":
        # 1. Latih model final pada SEMUA data (berita + sintetis) dengan 3 seed
        seed_dirs = []
        for s in SEEDS:
            out_dir = MODELS_DIR / "finetuned" / f"e5_seed{s}"
            print(f"\nTraining final model seed={s}, epochs={args.epochs} on {len(all_rows)} cases...")
            mod, _, hist = train_one_run(
                all_rows, [], pasal_map, doc_ids, passages_prefixed,
                epochs=args.epochs, seed=s, device=device, save_dir=out_dir,
                batch_size=batch_size, grad_accum=grad_accum,
                max_length=max_length, unfreeze_embeddings=unfreeze_embeddings,
            )
            del mod
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"  Seed {s} final loss={hist[-1]['train_loss']:.4f}, peak_VRAM={hist[-1]['peak_vram_mb']}MB -> saved to {out_dir}")
            seed_dirs.append((s, out_dir))

        # 2. Evaluasi pada test_cases.json (pasal_only): Utama = 65 berita (CASE_011-075), Tambahan = 35 simulasi
        berita_test = [c for c in test_cases if 11 <= int(c["case_id"].split("_")[1]) <= 75]
        simulasi_test = [c for c in test_cases if c not in berita_test]
        assert len(berita_test) == 65 and len(simulasi_test) == 35

        bm25 = BM25Retriever(pasal_only_texts)
        tfidf = TFIDFRetriever(pasal_only_texts)
        model_source, local_only = resolve_base_e5_source()
        e5_base = SentenceTransformer(model_source, device=device, local_files_only=local_only)
        dense_base = DenseE5Retriever(e5_base, pasal_only_texts)
        hybrid_fuser = HybridRRFRetriever(num_docs=len(corpus), k=RRF_K)

        def aggregate_seeds(grp_name: str, method_prefix: str, metrics_list: list[dict]) -> list[dict]:
            mean_row = {"subset": grp_name, "method": f"{method_prefix}_Mean3Seed", "seed": "mean"}
            std_row = {"subset": grp_name, "method": f"{method_prefix}_Std3Seed", "seed": "std"}
            for k in ["recall_at_3", "recall_at_5", "mrr", "ndcg_at_5"]:
                vals = [m[k] for m in metrics_list]
                mean_row[k] = round(float(np.mean(vals)), 4)
                std_row[k] = round(float(np.std(vals)), 4)
            return [mean_row, std_row]

        test_rows = []
        for grp_name, subset in [("Utama_Berita_65", berita_test), ("Tambahan_Simulasi_35", simulasi_test), ("Semua_100", test_cases)]:
            bm25_ranks = [bm25.rank(c["kronologi"]) for c in subset]
            tfidf_ranks = [tfidf.rank(c["kronologi"]) for c in subset]
            e5_base_ranks = [dense_base.rank(c["kronologi"]) for c in subset]
            hyb_base_ranks = [
                hybrid_fuser.fuse([b, t, e], weights=[1.0, 1.2, 1.0], apply_cluster_boost=False)
                for b, t, e in zip(bm25_ranks, tfidf_ranks, e5_base_ranks)
            ]

            for m_name, ranks in [
                ("BM25", bm25_ranks),
                ("TFIDF_Ngram", tfidf_ranks),
                ("E5_Asli", e5_base_ranks),
                ("Hybrid_RRF_Asli", hyb_base_ranks),
            ]:
                res = score_rankings(ranks, subset, doc_ids)
                test_rows.append({"subset": grp_name, "method": m_name, "seed": "-", **{k: round(v, 4) for k, v in res.items()}})

            ft_metrics = []
            hyb_ft_metrics = []
            for s, s_dir in seed_dirs:
                tok = AutoTokenizer.from_pretrained(str(s_dir), local_files_only=True)
                mod = AutoModel.from_pretrained(str(s_dir), local_files_only=True).to(device)
                ft_ranks = rank_cases_dense(mod, tok, subset, passages_prefixed, device, max_length=max_length)
                hyb_ft_ranks = [
                    hybrid_fuser.fuse([b, t, e], weights=[1.0, 1.2, 1.2], apply_cluster_boost=False)
                    for b, t, e in zip(bm25_ranks, tfidf_ranks, ft_ranks)
                ]
                res_ft = score_rankings(ft_ranks, subset, doc_ids)
                res_hyb = score_rankings(hyb_ft_ranks, subset, doc_ids)
                ft_metrics.append(res_ft)
                hyb_ft_metrics.append(res_hyb)
                test_rows.append({"subset": grp_name, "method": "E5_Finetuned", "seed": str(s), **{k: round(v, 4) for k, v in res_ft.items()}})
                test_rows.append({"subset": grp_name, "method": "Hybrid_RRF_Finetuned", "seed": str(s), **{k: round(v, 4) for k, v in res_hyb.items()}})

            test_rows.extend(aggregate_seeds(grp_name, "E5_Finetuned", ft_metrics))
            test_rows.extend(aggregate_seeds(grp_name, "Hybrid_RRF_Finetuned", hyb_ft_metrics))

        out_csv = RESULTS_DIR / "hasil_finetune_test.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["subset", "method", "seed", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_5"])
            writer.writeheader()
            writer.writerows(test_rows)

        print("\n=== HASIL UJI AKHIR (pasal_only) ===")
        for r in test_rows:
            if r["seed"] in ("-", "mean", "std"):
                print(f"{r['subset']:<22} | {r['method']:<24} | R@3={r['recall_at_3']:.4f} | R@5={r['recall_at_5']:.4f} | MRR={r['mrr']:.4f} | NDCG@5={r['ndcg_at_5']:.4f}")

        # Plot perbandingan utama (65 berita)
        utama = {r["method"]: r for r in test_rows if r["subset"] == "Utama_Berita_65" and r["seed"] in ("-", "mean")}
        m_labels = ["BM25", "TFIDF_Ngram", "E5_Asli", "E5_Finetuned_Mean3Seed", "Hybrid_RRF_Finetuned_Mean3Seed"]
        short_labels = ["BM25", "TFIDF_Ngram", "E5 Asli", "E5 Fine-Tuned\n(Mean 3 Seed)", "Hybrid RRF\n(BM25+TFIDF+E5 FT)"]
        fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
        x = np.arange(len(m_labels))
        w = 0.2
        for i, (mk, ml, col) in enumerate([("recall_at_3", "Recall@3", "#2563eb"), ("recall_at_5", "Recall@5", "#10b981"), ("mrr", "MRR", "#f59e0b"), ("ndcg_at_5", "NDCG@5", "#8b5cf6")]):
            vals = [float(utama[m][mk]) for m in m_labels]
            bars = ax.bar(x + (i - 1.5) * w, vals, w, label=ml, color=col)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.3, 1.0)
        ax.set_title("Hasil Uji Utama: 65 Kasus Berita Asli (pasal_only)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "finetune_test_comparison.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved final test CSV & chart to {out_csv} and {CHARTS_DIR / 'finetune_test_comparison.png'}")


if __name__ == "__main__":
    main()
