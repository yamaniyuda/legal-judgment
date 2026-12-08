import math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RRF_K
from src.data_loader import build_passages, load_data
from src.models import BM25Retriever, HybridRRFRetriever, TFIDFRetriever
from scripts.app_nlp_ir import preprocess_and_expand

SLANG_CASES = [
    ("Admin slot judol promosi link situs taruhan online di instagram", ["UU_ITE_27_2", "UU_ITE_45_3"]),
    ("Hacker bobol akun dan sistem pengamanan server kantor tanpa izin", ["UU_ITE_30_1", "UU_ITE_30_3", "UU_ITE_46_1", "UU_ITE_46_3"]),
    ("Pelaku menyebar foto pribadi korban untuk memeras uang atau sextortion", ["UU_ITE_27B_2", "UU_ITE_45_9"]),
    ("Akun medsos menyebar hoaks bohong yang bikin kerusuhan di masyarakat", ["UU_ITE_28_3", "UU_ITE_45A_3"]),
    ("Kena scam belanja online penjual palsu bawa kabur uang transferan", ["UU_ITE_28_1", "UU_ITE_45A_1"]),
    ("Penagih pinjol ilegal mengancam dan menyebar data pribadi kontak HP", ["UU_ITE_27B_1", "UU_ITE_27B_2", "UU_PDP_65_3", "UU_PDP_67_3"]),
    ("Pelaku doxing menyebarkan alamat rumah dan NIK KTP orang tanpa izin", ["UU_PDP_65_3", "UU_PDP_67_3"]),
    ("Oknum menyadap percakapan telepon dan chat pribadi secara diam-diam", ["UU_ITE_31_1", "UU_ITE_31_2", "UU_ITE_47"]),
    ("Netizen memfitnah dan mencemarkan nama baik pejabat di kolom komentar", ["UU_ITE_27A", "UU_ITE_45_4"]),
    ("Pelaku mengirim video asusila dan pornografi lewat grup whatsapp", ["UU_ITE_27_1", "UU_ITE_45_1"]),
    ("Memalsukan KTP dan dokumen digital agar terlihat seperti data otentik", ["UU_ITE_35", "UU_ITE_51_1"]),
    ("Retas rekening bank dan curi saldo nasabah lewat link phishing", ["UU_ITE_30_2", "UU_ITE_32_2", "UU_ITE_46_2"]),
    ("Pelaku ancam bunuh korban lewat DM media sosial setiap malam", ["UU_ITE_29", "UU_ITE_45B"]),
    ("Bobol website pemerintah lalu mengubah tampilan dan hapus data", ["UU_ITE_32_1", "UU_ITE_32_2", "UU_ITE_48_1", "UU_ITE_48_2"]),
    ("Bocor data pelanggan marketplace dijual di forum gelap oleh orang dalam", ["UU_PDP_65_1", "UU_PDP_65_2", "UU_PDP_65_3", "UU_ITE_32_2"]),
    ("Influencer promosi judi online berkedok game penghasil uang", ["UU_ITE_27_2", "UU_ITE_45_3"]),
    ("Pelaku mengelabui korban dengan tipu daya investasi bodong di telegram", ["UU_ITE_28_1", "UU_ITE_45A_1", "KUHP_378"]),
    ("Seseorang menyebarkan ujaran kebencian SARA untuk memicu permusuhan", ["UU_ITE_28_2", "UU_ITE_45A_2"]),
    ("Menggelapkan uang perusahaan yang dititipkan ke rekening pribadi", ["KUHP_372", "KUHP_374"]),
    ("Mencuri data rahasia perusahaan lalu memindahkannya ke flashdisk pribadi", ["UU_ITE_32_2", "UU_ITE_48_2", "UU_ITE_30_2"]),
]

def eval_slang(ranks_list, gt_list):
    r1 = r3 = r5 = mrr = 0.0
    n = len(gt_list)
    for ranked_ids, gt in zip(ranks_list, gt_list):
        gt_set = set(gt)
        if any(pid in gt_set for pid in ranked_ids[:1]): r1 += 1
        if any(pid in gt_set for pid in ranked_ids[:3]): r3 += 1
        if any(pid in gt_set for pid in ranked_ids[:5]): r5 += 1
        for idx, pid in enumerate(ranked_ids, start=1):
            if pid in gt_set:
                mrr += 1.0 / idx
                break
    return round(r1/n*100, 2), round(r3/n*100, 2), round(r5/n*100, 2), round(mrr/n, 4)

corpus, _ = load_data()
passages = build_passages(corpus, "with_penjelasan")
id_list = [d["id_pasal"] for d in corpus]
bm25 = BM25Retriever(passages)
tfidf = TFIDFRetriever(passages)
rrf = HybridRRFRetriever(num_docs=len(corpus), k=RRF_K)

gt_all = [g for _, g in SLANG_CASES]
configs = [
    ("BM25 (Tanpa Ekspansi)", False, "bm25"),
    ("BM25 + Sinonim", True, "bm25"),
    ("TF-IDF (Tanpa Ekspansi)", False, "tfidf"),
    ("TF-IDF + Sinonim", True, "tfidf"),
    ("Hybrid RRF (Tanpa Ekspansi)", False, "rrf"),
    ("Hybrid RRF + Sinonim (Sistem)", True, "rrf"),
]

print("=== 20-QUERY INFORMAL/SLANG ABLATION ===")
for label, use_exp, mode in configs:
    ranks = []
    for q_raw, _ in SLANG_CASES:
        q = preprocess_and_expand(q_raw)[0] if use_exp else q_raw
        if mode == "bm25":
            idxs = bm25.rank(q)
        elif mode == "tfidf":
            idxs = tfidf.rank(q)
        else:
            idxs = rrf.fuse([bm25.rank(q), tfidf.rank(q)], weights=[1.0, 1.2], apply_cluster_boost=False)
        ranks.append([id_list[i] for i in idxs])
    r1, r3, r5, mrr = eval_slang(ranks, gt_all)
    print(f"{label:32s} | R@1={r1:5.2f}% | R@3={r3:5.2f}% | R@5={r5:5.2f}% | MRR={mrr:.4f}")
