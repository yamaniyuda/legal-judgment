"""Antarmuka web HTML sederhana berbasis NLP + IR klasik (BM25 + TF-IDF RRF, tanpa model AI)."""

import argparse
import html
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import E5_LOCAL_DIR, E5_MODEL_NAME, RRF_K
from src.data_loader import build_passages, load_data
from src.models import BM25Retriever, HybridRRFRetriever, TFIDFRetriever

SANCTION_MAP = {
    "UU_ITE_27_1": "UU_ITE_45_1",
    "UU_ITE_27_2": "UU_ITE_45_3",
    "UU_ITE_27A": "UU_ITE_45_4",
    "UU_ITE_27B_1": "UU_ITE_45_8",
    "UU_ITE_27B_2": "UU_ITE_45_9",
    "UU_ITE_28_1": "UU_ITE_45A_1",
    "UU_ITE_28_2": "UU_ITE_45A_2",
    "UU_ITE_29": "UU_ITE_45B",
    "UU_ITE_30_1": "UU_ITE_46_1",
    "UU_ITE_30_2": "UU_ITE_46_2",
    "UU_ITE_30_3": "UU_ITE_46_3",
    "UU_ITE_32_1": "UU_ITE_48_1",
    "UU_ITE_32_2": "UU_ITE_48_2",
    "UU_ITE_32_3": "UU_ITE_48_3",
    "UU_ITE_35": "UU_ITE_51_1",
}

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau", "adalah",
    "ini", "itu", "tersebut", "dalam", "oleh", "sebagai", "atas", "karena", "agar",
    "jika", "apabila", "bagi", "bahwa", "secara", "telah", "sudah", "akan", "dapat",
    "bisa", "harus", "tidak", "bukan", "juga", "serta", "setiap", "orang", "seorang",
    "apa", "bagaimana", "kenapa", "mengapa", "siapa", "kapan", "dimana", "tolong",
    "jelaskan", "sebutkan", "tentang", "mengenai", "terhadap", "melalui", "antara",
}

LEGAL_SYNONYMS = {
    "judol": ["perjudian", "judi", "permainan judi"],
    "judi": ["perjudian", "muatan perjudian"],
    "hack": ["akses ilegal", "sistem elektronik", "menjebol", "sistem pengamanan"],
    "hacker": ["akses ilegal", "sistem elektronik", "tanpa hak"],
    "retas": ["akses ilegal", "sistem elektronik", "menerobos"],
    "bobol": ["akses ilegal", "menerobos", "sistem pengamanan", "memindahkan"],
    "hoaks": ["berita bohong", "menyesatkan", "palsu"],
    "bohong": ["berita bohong", "menyesatkan", "kerugian konsumen"],
    "tipu": ["penipuan", "muslihat", "rangkaian kebohongan", "menguntungkan diri"],
    "scam": ["penipuan", "rangkaian kebohongan", "elektronik"],
    "fitnah": ["kehormatan", "nama baik", "menuduhkan"],
    "cemar": ["kehormatan", "nama baik", "menyerang kehormatan"],
    "peras": ["pemerasan", "pengancaman", "memaksa", "menguntungkan diri"],
    "ancam": ["ancaman kekerasan", "menakut-nakuti", "pengancaman"],
    "bocor": ["mengungkapkan", "data pribadi", "tanpa hak"],
    "doxing": ["mengungkapkan", "data pribadi", "bukan miliknya"],
    "asusila": ["kesusilaan", "melanggar kesusilaan"],
    "pornografi": ["kesusilaan", "melanggar kesusilaan"],
    "gelap": ["penggelapan", "memiliki dengan melawan hukum"],
    "curi": ["pencurian", "mengambil barang"],
    "palsu": ["pemalsuan", "surat palsu", "manipulasi", "seolah-olah data yang otentik"],
    "sadap": ["intersepsi", "penyadapan"],
    "pinjol": ["data pribadi", "pengancaman", "menagih", "elektronik"],
}


def preprocess_and_expand(prompt: str) -> tuple[str, list[str]]:
    """Normalisasi teks, buang stopwords, dan perluas kueri memakai kamus sinonim hukum."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", prompt.lower())
    tokens = [t for t in cleaned.split() if len(t) > 1 and t not in STOPWORDS_ID]
    expanded = list(tokens)
    for tok in tokens:
        for key, syns in LEGAL_SYNONYMS.items():
            if re.fullmatch(
                rf"(me|mem|men|meng|meny|pe|pem|pen|peng|peny|ber|di|ter|ke|se)?{re.escape(key)}(an|i|kan|nya|lah)?",
                tok,
            ):
                expanded.extend(syns)
    # Hapus duplikat dengan mempertahankan urutan
    seen = set()
    unique_terms = []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            unique_terms.append(t)
    return " ".join(unique_terms) if unique_terms else prompt, unique_terms


def detect_intent(prompt: str) -> str:
    """Deteksi maksud pertanyaan secara rule-based (regex)."""
    p = prompt.lower()
    if re.search(r"\b(hukuman|pidana|penjara|denda|sanksi|ancaman|berapa tahun)\b", p):
        return "sanksi"
    if re.search(r"\b(apa itu|pengertian|definisi|dimaksud dengan|jelaskan)\b", p):
        return "definisi"
    return "analisis_pasal"


def format_pasal_label(doc: dict, with_dash: bool = False) -> str:
    """Memformat label pasal + ayat + nama UU tanpa duplikasi kata 'Ayat'."""
    ay = str(doc.get("ayat") or "").strip()
    if ay in ("-", "", "None"):
        ayat_str = ""
    elif ay.lower().startswith("ayat"):
        ayat_str = f" {ay}"
    else:
        ayat_str = f" Ayat ({ay})"
    sep = " - " if with_dash else " "
    return f"{doc['nomor_pasal']}{ayat_str}{sep}{doc['nama_uu']}"


def extract_key_sentences(query_expanded: str, text: str, max_sentences: int = 2) -> list[str]:
    """Memilih kalimat paling relevan dari teks pasal memakai skor TF-IDF (tanpa model)."""
    raw_sents = [
        s.strip()
        for s in re.split(r"(?<!\b[a-zA-Z0-9])(?<=[.!?])\s+|\n+", text)
        if len(s.strip()) >= 20
    ]
    if not raw_sents:
        return [text.strip()]
    if len(raw_sents) <= max_sentences:
        return raw_sents

    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform([query_expanded] + raw_sents)
    sims = (mat[0] @ mat[1:].T).toarray().ravel()
    top_idx = sorted(np.argsort(-sims)[:max_sentences])
    return [raw_sents[i] for i in top_idx]


class NLPIREngine:
    """Mesin penjawab prompt berbasis NLP klasik + BM25 & TF-IDF RRF (tanpa model)."""

    def __init__(self):
        self.corpus, _ = load_data()
        self.corpus_map = {d["id_pasal"]: d for d in self.corpus}
        self.passages = build_passages(self.corpus, "with_penjelasan")
        self.bm25 = BM25Retriever(self.passages)
        self.tfidf = TFIDFRetriever(self.passages)
        self.rrf = HybridRRFRetriever(num_docs=len(self.corpus), k=RRF_K)

    def answer(self, prompt: str, top_k: int = 3) -> dict:
        expanded_query, terms = preprocess_and_expand(prompt)
        intent = detect_intent(prompt)

        r_bm25 = self.bm25.rank(expanded_query)
        r_tfidf = self.tfidf.rank(expanded_query)
        fused = self.rrf.fuse([r_bm25, r_tfidf], weights=[1.0, 1.2], apply_cluster_boost=False)

        top_docs = [self.corpus[i] for i in fused[:top_k]]
        primary = top_docs[0]
        pasal_label = format_pasal_label(primary)

        bunyi_sents = extract_key_sentences(expanded_query, primary["bunyi_pasal"], max_sentences=2)
        penj_sents = extract_key_sentences(expanded_query, primary.get("penjelasan_pasal", ""), max_sentences=1)

        if intent == "sanksi":
            intro = f"Berdasarkan pertanyaan Anda mengenai sanksi/ketentuan pidana, aturan yang paling relevan adalah {pasal_label} ({primary['kategori']})."
        elif intent == "definisi":
            intro = f"Berdasarkan pertanyaan Anda, penjelasan yang paling sesuai tercantum dalam {pasal_label} ({primary['kategori']})."
        else:
            intro = f"Berdasarkan uraian peristiwa pada prompt Anda, ketentuan hukum yang paling relevan adalah {pasal_label} dalam kategori {primary['kategori']}."

        parts = [intro, f"Inti ketentuan pasal tersebut menyatakan bahwa: {' '.join(bunyi_sents)}"]
        if penj_sents and penj_sents[0] and penj_sents[0] not in " ".join(bunyi_sents):
            parts.append(f"Penjelasannya menegaskan: {' '.join(penj_sents)}")

        sanksi_id = SANCTION_MAP.get(primary["id_pasal"])
        if sanksi_id and sanksi_id in self.corpus_map:
            s_doc = self.corpus_map[sanksi_id]
            s_label = format_pasal_label(s_doc)
            parts.append(f"Ketentuan pidana terkait diatur dalam {s_label}: {s_doc['bunyi_pasal']}")

        if len(top_docs) > 1:
            lainnya = [format_pasal_label(d) for d in top_docs[1:]]
            parts.append(f"Ketentuan terkait lainnya yang juga relevan adalah {', '.join(lainnya)}.")

        return {
            "response": "\n\n".join(parts),
            "intent": intent,
            "expanded_terms": terms[:20],
            "top_pasal": [
                {
                    "id_pasal": d["id_pasal"],
                    "label": format_pasal_label(d, with_dash=True),
                    "kategori": d["kategori"],
                    "bunyi_pasal": d["bunyi_pasal"],
                }
                for d in top_docs
            ],
        }


class SemanticEvaluator:
    """Evaluator kemiripan semantik (hanya untuk mengukur kesamaan Output Sistem vs Output AI)."""

    def __init__(self):
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if E5_LOCAL_DIR.exists() and any(E5_LOCAL_DIR.iterdir()):
                self._model = SentenceTransformer(str(E5_LOCAL_DIR), local_files_only=True)
            else:
                self._model = SentenceTransformer(E5_MODEL_NAME)
        return self._model

    def compare(self, system_text: str, ai_text: str) -> dict:
        model = self._get_model()
        embs = model.encode(
            [f"passage: {system_text}", f"passage: {ai_text}"],
            normalize_embeddings=True,
        )
        sem_sim = float(np.dot(embs[0], embs[1]))
        sem_pct = round(max(0.0, min(1.0, sem_sim)) * 100.0, 2)

        vec = TfidfVectorizer(ngram_range=(1, 2))
        mat = vec.fit_transform([system_text, ai_text])
        lex_sim = float((mat[0] @ mat[1].T).toarray()[0, 0])
        lex_pct = round(max(0.0, min(1.0, lex_sim)) * 100.0, 2)

        return {
            "semantic_similarity_pct": sem_pct,
            "lexical_tfidf_pct": lex_pct,
            "passed_95": sem_pct >= 95.0,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NLP + IR Legal QA (Tanpa AI Model)</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: #f4f6f9; color: #1f2937; padding: 24px; }
    .container { max-width: 820px; margin: 0 auto; background: #fff; border-radius: 12px; padding: 24px 28px; box-shadow: 0 2px 12px rgba(0,0,0,0.07); }
    h1 { margin: 0 0 6px; font-size: 22px; color: #111827; }
    .subtitle { margin: 0 0 18px; font-size: 13px; color: #6b7280; }
    .badge { display: inline-block; background: #e0f2fe; color: #0369a1; font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 999px; margin-bottom: 12px; }
    textarea { width: 100%; min-height: 110px; padding: 12px; border: 1px solid #d1d5db; border-radius: 8px; font-size: 14px; resize: vertical; }
    textarea:focus { outline: none; border-color: #2563eb; }
    .actions { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .btn-sec { background: #e5e7eb; color: #111827; font-weight: 500; padding: 7px 12px; font-size: 12px; }
    .btn-sec:hover { background: #d1d5db; }
    .examples { margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; }
    .chip { background: #f3f4f6; border: 1px solid #e5e7eb; color: #374151; padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }
    .chip:hover { background: #e5e7eb; }
    .card { margin-top: 22px; padding: 16px; border-radius: 10px; background: #f9fafb; border: 1px solid #e5e7eb; }
    .card h2 { margin: 0 0 10px; font-size: 15px; color: #111827; display: flex; justify-content: space-between; align-items: center; }
    .resp-text { white-space: pre-wrap; line-height: 1.6; font-size: 14px; color: #1f2937; }
    .meta { margin-top: 12px; font-size: 12px; color: #4b5563; }
    .pasal-item { margin-top: 10px; padding: 10px 12px; background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; font-size: 13px; }
    .pasal-title { font-weight: 600; color: #1e40af; margin-bottom: 4px; }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge">Murni NLP + IR (BM25 + TF-IDF RRF) • Tanpa AI Model</span>
    <h1>Asisten Tanya Jawab Hukum (NLP + Information Retrieval)</h1>
    <p class="subtitle">Masukkan prompt atau kronologi kasus. Sistem memproses prompt dengan NLP (stopword &amp; ekspansi sinonim), mencari pasal lewat BM25 + TF-IDF RRF, dan menyusun balasan ekstraktif tanpa model AI.</p>

    <textarea id="prompt" placeholder="Contoh: Seseorang meretas sistem bank dan memindahkan dana nasabah secara ilegal..."></textarea>
    <div class="actions">
      <button onclick="sendPrompt()">Kirim Prompt</button>
    </div>

    <div class="examples">
      <span class="chip" onclick="useEx('Pelaku menyebarkan foto pribadi korban tanpa izin di media sosial untuk memeras uang.')">Contoh: Pemerasan &amp; Data Pribadi</span>
      <span class="chip" onclick="useEx('Seorang pemuda mengelola situs judi online dan mempromosikannya lewat media sosial.')">Contoh: Judi Online</span>
      <span class="chip" onclick="useEx('Tersangka menjebol sistem elektronik perusahaan untuk mencuri data nasabah.')">Contoh: Akses Ilegal / Peretasan</span>
    </div>

    <div id="output" class="card" style="display:none;">
      <h2>
        <span>Balasan Sistem (NLP + IR)</span>
        <button class="btn-sec" onclick="copyResp()">Salin Balasan</button>
      </h2>
      <div id="respText" class="resp-text"></div>
      <div id="metaInfo" class="meta"></div>
      <div id="pasalList"></div>
    </div>

    <div class="card">
      <h2>Bandingkan Kemiripan Semantik dengan Output AI</h2>
      <p class="subtitle" style="margin-bottom:10px;">Tempel jawaban AI (ChatGPT/Gemini) untuk prompt yang sama guna menghitung persentase kemiripan semantik terhadap balasan NLP + IR di atas.</p>
      <textarea id="aiOutput" placeholder="Tempel output AI di sini..."></textarea>
      <div class="actions">
        <button onclick="compareAI()">Hitung Kemiripan Semantik</button>
      </div>
      <div id="cmpResult" class="meta" style="margin-top:10px; font-size:13px;"></div>
    </div>
  </div>

  <script>
    function useEx(txt) {
      document.getElementById('prompt').value = txt;
    }
    function copyResp() {
      const text = document.getElementById('respText').innerText;
      navigator.clipboard.writeText(text);
    }
    async function sendPrompt() {
      const prompt = document.getElementById('prompt').value.trim();
      if (!prompt) return;
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt })
      });
      const data = await res.json();
      document.getElementById('output').style.display = 'block';
      document.getElementById('respText').innerText = data.response;
      document.getElementById('metaInfo').innerText =
        'Intent: ' + data.intent + ' | Kata kunci NLP: ' + data.expanded_terms.join(', ');
      const list = document.getElementById('pasalList');
      list.innerHTML = '';
      data.top_pasal.forEach((p, idx) => {
        const div = document.createElement('div');
        div.className = 'pasal-item';
        const titleEl = document.createElement('div');
        titleEl.className = 'pasal-title';
        titleEl.textContent = `#${idx+1} ${p.label} [${p.id_pasal}]`;
        const bodyEl = document.createElement('div');
        bodyEl.textContent = p.bunyi_pasal;
        div.appendChild(titleEl);
        div.appendChild(bodyEl);
        list.appendChild(div);
      });
    }
    async function compareAI() {
      const system_text = document.getElementById('respText').innerText.trim();
      const ai_text = document.getElementById('aiOutput').value.trim();
      const cmpEl = document.getElementById('cmpResult');
      if (!system_text) {
        cmpEl.textContent = 'Jalankan "Kirim Prompt" terlebih dahulu untuk mendapatkan balasan sistem.';
        return;
      }
      if (!ai_text) {
        cmpEl.textContent = 'Tempelkan output AI terlebih dahulu.';
        return;
      }
      cmpEl.textContent = 'Menghitung kemiripan semantik...';
      const res = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ system_text, ai_text })
      });
      const data = await res.json();
      const status = data.passed_95 ? 'MEMENUHI TARGET (>= 95%)' : 'BELUM MENCAPAI 95%';
      cmpEl.innerHTML = '';
      const strong = document.createElement('strong');
      strong.style.color = data.passed_95 ? '#047857' : '#b45309';
      strong.textContent = `Kemiripan Semantik: ${data.semantic_similarity_pct}% (${status}) | Kemiripan Leksikal TF-IDF: ${data.lexical_tfidf_pct}%`;
      cmpEl.appendChild(strong);
    }
  </script>
</body>
</html>
"""


def make_handler(engine: NLPIREngine, evaluator: SemanticEvaluator):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            payload = json.loads(raw or "{}")

            if self.path == "/api/ask":
                prompt = str(payload.get("prompt", "")).strip()
                result = engine.answer(prompt) if prompt else {"response": "Prompt kosong.", "intent": "-", "expanded_terms": [], "top_pasal": []}
            elif self.path == "/api/compare":
                sys_txt = str(payload.get("system_text", "")).strip()
                ai_txt = str(payload.get("ai_text", "")).strip()
                result = evaluator.compare(sys_txt, ai_txt) if (sys_txt and ai_txt) else {"semantic_similarity_pct": 0.0, "lexical_tfidf_pct": 0.0, "passed_95": False}
            else:
                self.send_error(404)
                return

            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Jalankan antarmuka web HTML NLP + IR tanpa model.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--test-prompt", type=str, default="", help="Uji satu prompt lewat CLI tanpa menjalankan server")
    parser.add_argument("--compare-ai", type=str, default="", help="Uji perbandingan semantik terhadap teks output AI contoh")
    args = parser.parse_args()

    engine = NLPIREngine()
    evaluator = SemanticEvaluator()
    if args.test_prompt:
        res = engine.answer(args.test_prompt)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.compare_ai:
            cmp_res = evaluator.compare(res["response"], args.compare_ai)
            print("Semantic Compare:", json.dumps(cmp_res, ensure_ascii=False, indent=2))
        return

    server = HTTPServer(("127.0.0.1", args.port), make_handler(engine, evaluator))
    print(f"Server NLP + IR berjalan di http://127.0.0.1:{args.port} (tekan Ctrl+C untuk berhenti)")
    server.serve_forever()


if __name__ == "__main__":
    main()
