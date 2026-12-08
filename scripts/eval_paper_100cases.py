import json
import math
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import E5_LOCAL_DIR, RRF_K
from src.data_loader import build_passages, load_data
from src.models import BM25Retriever, HybridRRFRetriever, TFIDFRetriever
from scripts.app_nlp_ir import NLPIREngine, preprocess_and_expand

def eval_ranking(ranks_list, gt_list):
    r1 = r3 = r5 = mrr = ndcg3 = 0.0
    n = len(gt_list)
    for ranked_ids, gt in zip(ranks_list, gt_list):
        gt_set = set(gt)
        if any(pid in gt_set for pid in ranked_ids[:1]):
            r1 += 1
        if any(pid in gt_set for pid in ranked_ids[:3]):
            r3 += 1
        if any(pid in gt_set for pid in ranked_ids[:5]):
            r5 += 1
        # MRR
        rr = 0.0
        for idx, pid in enumerate(ranked_ids, start=1):
            if pid in gt_set:
                rr = 1.0 / idx
                break
        mrr += rr
        # NDCG@3
        dcg = sum((1.0 / math.log2(idx + 1)) for idx, pid in enumerate(ranked_ids[:3], start=1) if pid in gt_set)
        idcg = sum((1.0 / math.log2(idx + 1)) for idx in range(1, min(len(gt_set), 3) + 1))
        ndcg3 += (dcg / idcg) if idcg > 0 else 0.0
    return {
        "N": n,
        "Recall@1": round(r1 / n * 100, 2),
        "Recall@3": round(r3 / n * 100, 2),
        "Recall@5": round(r5 / n * 100, 2),
        "MRR": round(mrr / n, 4),
        "NDCG@3": round(ndcg3 / n, 4),
    }

corpus, test_cases = load_data()
passages = build_passages(corpus, "with_penjelasan")
id_list = [d["id_pasal"] for d in corpus]
corpus_map = {d["id_pasal"]: d for d in corpus}

bm25 = BM25Retriever(passages)
tfidf = TFIDFRetriever(passages)
rrf = HybridRRFRetriever(num_docs=len(corpus), k=RRF_K)

gt_all = [c["ground_truth_pasal"] for c in test_cases]
ite_mask = [any("UU_ITE" in g for g in gt) for gt in gt_all]

configs = [
    ("BM25 (Tanpa Ekspansi)", False, "bm25"),
    ("BM25 + Sinonim", True, "bm25"),
    ("TF-IDF (Tanpa Ekspansi)", False, "tfidf"),
    ("TF-IDF + Sinonim", True, "tfidf"),
    ("Hybrid RRF (Tanpa Ekspansi)", False, "rrf"),
    ("Hybrid RRF + Sinonim (Sistem)", True, "rrf"),
]

print("=== ABLATION STUDY ON 100 TEST CASES ===")
ablation_rows = []
for label, use_exp, mode in configs:
    all_ranks = []
    for c in test_cases:
        q = preprocess_and_expand(c["kronologi"])[0] if use_exp else c["kronologi"]
        if mode == "bm25":
            idxs = bm25.rank(q)
        elif mode == "tfidf":
            idxs = tfidf.rank(q)
        else:
            r1 = bm25.rank(q)
            r2 = tfidf.rank(q)
            idxs = rrf.fuse([r1, r2], weights=[1.0, 1.2], apply_cluster_boost=False)
        all_ranks.append([id_list[i] for i in idxs])

    m_all = eval_ranking(all_ranks, gt_all)
    m_ite = eval_ranking([r for r, ok in zip(all_ranks, ite_mask) if ok], [g for g, ok in zip(gt_all, ite_mask) if ok])
    print(f"{label:32s} | All(100): R@1={m_all['Recall@1']:5.2f}% R@3={m_all['Recall@3']:5.2f}% R@5={m_all['Recall@5']:5.2f}% MRR={m_all['MRR']:.4f} NDCG@3={m_all['NDCG@3']:.4f}")
    print(f"{'':32s} | ITE( 94): R@1={m_ite['Recall@1']:5.2f}% R@3={m_ite['Recall@3']:5.2f}% R@5={m_ite['Recall@5']:5.2f}% MRR={m_ite['MRR']:.4f} NDCG@3={m_ite['NDCG@3']:.4f}")
    ablation_rows.append({"Method": label, "All_100": m_all, "ITE_94": m_ite})

# Semantic & Lexical Similarity across 100 test cases (against ground truth pasal text)
print("\n=== SEMANTIC & LEXICAL EVALUATION ACROSS 100 CASES ===")
from sentence_transformers import SentenceTransformer
e5 = SentenceTransformer(str(E5_LOCAL_DIR))
engine = NLPIREngine()

sem_scores = []
lex_scores = []
for c in test_cases:
    res = engine.answer(c["kronologi"], top_k=3)
    sys_txt = res["response"]
    gt_doc = corpus_map[c["ground_truth_pasal"][0]]
    ref_txt = f"{gt_doc['bunyi_pasal']} {gt_doc.get('penjelasan_pasal', '')}".strip()

    emb = e5.encode([f"passage: {sys_txt}", f"passage: {ref_txt}"], normalize_embeddings=True)
    sim_sem = float(np.clip(np.dot(emb[0], emb[1]), 0.0, 1.0)) * 100.0
    sem_scores.append(sim_sem)

    tv = TfidfVectorizer(ngram_range=(1, 2))
    mat = tv.fit_transform([sys_txt, ref_txt])
    sim_lex = float((mat[0] @ mat[1].T).toarray()[0, 0]) * 100.0
    lex_scores.append(sim_lex)

sem_arr = np.array(sem_scores)
lex_arr = np.array(lex_scores)
print(f"Sim_semantik (N=100): mean={sem_arr.mean():.2f}%, std={sem_arr.std():.2f}%, median={np.median(sem_arr):.2f}%, min={sem_arr.min():.2f}%, max={sem_arr.max():.2f}%")
print(f"Sim_leksikal (N=100): mean={lex_arr.mean():.2f}%, std={lex_arr.std():.2f}%, median={np.median(lex_arr):.2f}%, min={lex_arr.min():.2f}%, max={lex_arr.max():.2f}%")

# Also check the sextortion prompt after OCR cleaning
prompt_sext = "Pelaku menyebarkan foto pribadi korban tanpa izin di media sosial untuk memeras uang"
res_sext = engine.answer(prompt_sext, top_k=3)
print("\nSextortion prompt top pasal:", [p["id_pasal"] for p in res_sext["top_pasal"]])
gt_sext = corpus_map["UU_ITE_27B_2"]
sanc_sext = corpus_map["UU_ITE_45_9"]
ref_sext = f"{gt_sext['bunyi_pasal']} {sanc_sext['bunyi_pasal']}"
emb_s = e5.encode([f"passage: {res_sext['response']}", f"passage: {ref_sext}"], normalize_embeddings=True)
print("Sextortion Sim_semantik vs clean pasal+sanksi:", round(float(np.clip(np.dot(emb_s[0], emb_s[1]), 0, 1)) * 100, 2), "%")

out_json = {
    "ablation": ablation_rows,
    "semantic_100": {
        "mean": round(float(sem_arr.mean()), 2),
        "std": round(float(sem_arr.std()), 2),
        "median": round(float(np.median(sem_arr)), 2),
        "min": round(float(sem_arr.min()), 2),
        "max": round(float(sem_arr.max()), 2),
    },
    "lexical_100": {
        "mean": round(float(lex_arr.mean()), 2),
        "std": round(float(lex_arr.std()), 2),
        "median": round(float(np.median(lex_arr)), 2),
        "min": round(float(lex_arr.min()), 2),
        "max": round(float(lex_arr.max()), 2),
    }
}
with open(r"c:\dev\collage\legal-judgment\results\paper_eval_100cases.json", "w", encoding="utf-8") as f:
    json.dump(out_json, f, indent=2, ensure_ascii=False)
