# Sistem Tanya Jawab Pasal UU ITE Tanpa Model AI Menggunakan Pemrosesan Bahasa Alami Klasik dan Information Retrieval Hibrida

**Abstrak**—Penentuan pasal Undang-Undang Informasi dan Transaksi Elektronik (UU ITE) atas kronologi perkara siber secara otomatis umumnya mengandalkan *Large Language Models* (LLM) atau *neural retriever* yang berisiko mengalami halusinasi nomor pasal serta membutuhkan sumber daya GPU. Pada skenario akademik dan implementasi yang melarang penggunaan model *machine learning* maupun jaringan saraf tiruan, Pemrosesan Bahasa Alami (*Natural Language Processing*/NLP) klasik yang dipadukan dengan *Information Retrieval* (IR) menawarkan solusi yang deterministik dan transparan. Makalah ini menyajikan sistem tanya jawab khusus **UU ITE** tanpa model AI (`scripts/app_nlp_ir.py`) di atas korpus terkurasi `data/pasal_corpus.json` (179 pasal, dengan **91 pasal inti UU ITE** yang mencakup UU No. 11 Tahun 2008, UU No. 19 Tahun 2016, dan UU No. 1 Tahun 2024 tentang Perubahan Kedua UU ITE, beserta pasal pendukung UU PDP dan KUHP). Pipeline sistem terdiri atas empat tahap bebas model: (1) pemfilteran *stopword* legal Indonesia dan perluasan kueri sinonim kejahatan siber UU ITE (seperti *judol*, *hack*, *scam*, *sextortion*, *hoaks*); (2) klasifikasi *intent* berbasis ekspresi reguler (`analisis_pasal`, `sanksi`, `definisi`); (3) pencarian *sparse* hibrida yang menggabungkan Okapi BM25 ($k_1=1.5, b=0.75$) dan TF-IDF multi-granularitas (word n-gram 1–2 serta *character n-gram* batas kata 3–5) via *Reciprocal Rank Fusion* ($k=60$); serta (4) ekstraksi kalimat pasal berbasis TF-IDF dan penyusunan templat jawaban pada antarmuka web HTML.

**Kata Kunci**—UU ITE, *Information Retrieval*, *Natural Language Processing*, Okapi BM25, TF-IDF, *Reciprocal Rank Fusion*, Tanya Jawab Ekstraktif.

---

## I. Pendahuluan

Pelanggaran ruang digital di Indonesia—seperti perjudian daring, akses ilegal (*hacking*), manipulasi dokumen elektronik, pencemaran nama baik, pengancaman/pemerasan (*sextortion*), dan penyebaran berita bohong—diatur dalam **Undang-Undang Informasi dan Transaksi Elektronik (UU ITE)** beserta perubahannya (UU No. 11 Tahun 2008, UU No. 19 Tahun 2016, dan UU No. 1 Tahun 2024). Memetakan uraian peristiwa atau pertanyaan masyarakat awam ke pasal dan ayat UU ITE yang tepat menjadi tantangan karena perbedaan kosakata antara istilah populer (*judol*, *bobol rekening*, *doxing*, *phishing*) dan rumusan formal undang-undang.

Meskipun model bahasa besar (*Large Language Models*/LLM) mampu menjawab pertanyaan hukum secara luwes, penggunaannya tidak diizinkan pada tugas NLP/IR bebas model dan berisiko menghasilkan halusinasi pasal (misalnya mencampuradukkan Pasal 27 ayat (3) lama dengan Pasal 27A baru). Oleh karena itu, kami merancang sistem tanya jawab khusus UU ITE yang **100% bebas model AI**, di mana seluruh jawaban diambil secara ekstraktif dari korpus terverifikasi (`data/pasal_corpus.json`) dan dirangkai menggunakan templat linguistik deterministik.

Kontribusi utama penelitian ini meliputi:
1. Prapemrosesan NLP khusus domain UU ITE dengan kamus perluasan sinonim kejahatan siber (`LEGAL_SYNONYMS`) untuk menjembatani bahasa populer ke rumusan delik UU ITE.
2. Mesin *sparse retrieval* hibrida berbasis Okapi BM25 dan TF-IDF *Word + Character N-gram* dengan *Reciprocal Rank Fusion* (RRF) yang tangguh terhadap variasi imbuhan Bahasa Indonesia (*retas/meretas/peretasan*) tanpa *neural embedding*.
3. Antarmuka web HTML ringan (`scripts/app_nlp_ir.py`) yang menyajikan balasan ekstraktif terstruktur beserta rincian pasal UU ITE yang dirujuk.

---

## II. Tinjauan Pustaka

Dalam *Information Retrieval* klasik, **Okapi BM25** [1] unggul dalam mencocokkan kata kunci spesifik peraturan berkat saturasi frekuensi term dan normalisasi panjang dokumen. Namun, teks hukum UU ITE sarat dengan variasi morfologi awalan dan akhiran Bahasa Indonesia. Penambahan **character n-gram TF-IDF** (`char_wb` 3–5) menangkap kemiripan subkata secara statistik tanpa memerlukan model neural maupun *stemmer* yang rawan memotong kata serapan siber.

Penggabungan peringkat BM25 dan TF-IDF menggunakan **Reciprocal Rank Fusion (RRF)** [2] meningkatkan stabilitas peringkat dibanding masing-masing metode secara terpisah. Selanjutnya, untuk menyusun jawaban tanpa model generatif, **ekstraksi kalimat berbasis skor TF-IDF** [3] memilih klausa pasal yang paling relevan terhadap prompt, lalu memasukkannya ke **templat NLG berbasis aturan** agar keluaran tetap alami dan bebas halusinasi.

---

## III. Arsitektur Sistem dan Metodologi

Sistem memproses setiap prompt pengguna $q$ melalui empat tahap berurutan tanpa model ML/DL:

### A. Korpus Pasal UU ITE (`data/pasal_corpus.json`)

Korpus utama memuat **179 pasal** terstruktur, dengan fokus domain pada **91 pasal UU ITE** (`UU_ITE_1` s.d. `UU_ITE_54`), terdiri atas **58 pasal** UU No. 11 Tahun 2008, **29 pasal** UU No. 1 Tahun 2024 (Perubahan Kedua UU ITE), **1 pasal** *jo.* UU No. 19 Tahun 2016, dan **3 pasal** *jo.* UU No. 1 Tahun 2024, serta didukung pasal terkait dari UU PDP (72 pasal) dan KUHP (16 pasal) yang kerap muncul dalam perkara siber. Setiap pasal diserialisasi memakai skema `with_penjelasan` (`src/data_loader.py`) yang memuat kategori delik, nomor pasal/ayat, bunyi pasal, dan penjelasan resmi.

Delik-delik inti UU ITE yang dicakup meliputi: **Pasal 27 ayat (1)** (kesusilaan), **Pasal 27 ayat (2)** (perjudian daring), **Pasal 27A** (pencemaran nama baik), **Pasal 27B** (pemerasan/pengancaman elektronik), **Pasal 28 ayat (1)–(3)** (berita bohong konsumen, ujaran kebencian SARA, hoaks kerusuhan), **Pasal 29** (ancaman kekerasan), **Pasal 30 ayat (1)–(3)** (akses ilegal/peretasan), **Pasal 32** (pengubahan/perusakan data elektronik), **Pasal 33** (gangguan sistem), **Pasal 35** (manipulasi dokumen otentik), serta ketentuan pidana **Pasal 45–52**.

### B. Tahap 1: Prapemrosesan NLP dan Perluasan Istilah Siber UU ITE

1. **Normalisasi & Pemfilteran Stopword**: Prompt $q$ diubah menjadi huruf kecil, dibersihkan dengan pola `[^a-zA-Z0-9\s]`, ditokenisasi, lalu disaring terhadap 46 *stopword* umum (`STOPWORDS_ID`) dan 34 kata pembuka baku pasal UU (`INDONESIAN_LEGAL_STOPWORDS`, seperti *setiap*, *orang*, *barang*, *siapa*).
2. **Perluasan Kueri Berbasis Leksikon (`LEGAL_SYNONYMS`)**: Token yang cocok dengan 22 entri kamus kejahatan siber diperluas otomatis ke istilah yuridis UU ITE, misalnya: *judol* $\rightarrow$ *perjudian, permainan judi*; *hack/retas/bobol* $\rightarrow$ *akses ilegal, sistem elektronik, menerobos, sistem pengamanan*; *palsu* $\rightarrow$ *manipulasi, seolah-olah data yang otentik*; *sadap* $\rightarrow$ *intersepsi, penyadapan*; *cemar/fitnah* $\rightarrow$ *kehormatan, nama baik, menuduhkan*; *peras/ancam* $\rightarrow$ *pemerasan, pengancaman*. Hasil perluasan membentuk kueri $q'$.

### C. Tahap 2: Deteksi Intent Berbasis Aturan

Klasifikator regex menentukan *intent* prompt ke dalam: `sanksi` (jika memuat kata *hukuman, pidana, penjara, denda, sanksi, ancaman*), `definisi` (*apa itu, pengertian, definisi, dimaksud dengan, jelaskan*), atau `analisis_pasal` (bawaan untuk kronologi kasus siber).

### D. Tahap 3: Information Retrieval Hibrida (BM25 + TF-IDF RRF)

1. **Okapi BM25 (`BM25Retriever`)**: Menghitung skor kecocokan token $q'$ (panjang $>2$) terhadap setiap pasal $d$ dengan $k_1 = 1.5$, $b = 0.75$:
   $$\text{BM25}(q', d) = \sum_{t \in q'} \text{IDF}(t) \cdot \frac{\text{tf}(t, d)\,(k_1 + 1)}{\text{tf}(t, d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
   dengan $\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$.

2. **TF-IDF Word + Character N-gram (`TFIDFRetriever`)**: Menggabungkan vektor TF-IDF *word n-gram* $(1, 2)$ berbobot $1.2$ dan *character n-gram* `char_wb` $(3, 5)$ berbobot $0.8$ (skala sublinear), lalu diurutkan dengan *cosine similarity*:
   $$\mathbf{v}(x) = \left[1.2\,\mathbf{v}_{\text{word}}(x) \;\Vert\; 0.8\,\mathbf{v}_{\text{char}}(x)\right], \quad \text{sim}(q', d) = \frac{\mathbf{v}(q') \cdot \mathbf{v}(d)}{\|\mathbf{v}(q')\|_2 \|\mathbf{v}(d)\|_2}$$

3. **Reciprocal Rank Fusion (`HybridRRFRetriever`)**: Menggabungkan peringkat BM25 dan TF-IDF dengan $k = 60$, $w_1 = 1.0$, $w_2 = 1.2$:
   $$\text{RRF}(d) = \frac{1.0}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1.2}{60 + \text{rank}_{\text{TFIDF}}(d)}$$
   dan mengambil 3 pasal peringkat teratas.

### E. Tahap 4: Seleksi Kalimat Ekstraktif dan Templat NLG

Dari pasal peringkat teratas $d^*$, `bunyi_pasal` dan `penjelasan_pasal` dipecah menjadi kalimat ($|s| \ge 20$ karakter) tanpa memutus penanda huruf/angka (`a.`, `b.`, `1.`). Kalimat dan $q'$ dibobotkan memakai TF-IDF $(1, 2)$-gram; 2 kalimat `bunyi_pasal` serta 1 kalimat `penjelasan_pasal` dengan *cosine similarity* tertinggi dipilih sesuai urutan baca dan disusun ke templat jawaban Bahasa Indonesia menurut *intent*, disertai 2 pasal terkait berikutnya ($d_2, d_3$).

---

## IV. Implementasi dan Contoh Keluaran

Sistem dijalankan melalui `scripts/app_nlp_ir.py` memakai `http.server`, `numpy`, `scipy`, dan `scikit-learn` pada `http://127.0.0.1:8000`. Pada pengujian prompt kronologi siber *"Pelaku menyebarkan foto pribadi korban tanpa izin di media sosial untuk memeras uang"*, sistem secara deterministik mengembalikan **Pasal 27B Ayat (2) UU No. 1 Tahun 2024 (Perubahan Kedua UU ITE)** sebagai pasal utama (kategori *Pengancaman Buka Rahasia / Sextortion*) beserta **Pasal 27A UU ITE** dan **Pasal 65 Ayat (3) UU PDP** sebagai ketentuan terkait.

---

## V. Diskusi dan Keterbatasan

1. **Akurasi Nomor Pasal vs. Cakupan Leksikon**: Seluruh kutipan bunyi dan nomor pasal UU ITE bersumber langsung dari `pasal_corpus.json` sehingga bebas halusinasi. Namun, pemetaan istilah baru di luar 22 entri `LEGAL_SYNONYMS` tetap bergantung pada kecocokan leksikal.
2. **Evaluasi Kemiripan Semantik dengan LLM**: Pengujian perbandingan semantik terhadap keluaran LLM pada prompt uji UU ITE (*cosine similarity* / BERTScore) memerlukan penyelarasan gaya templat jawaban agar struktur uraian pasal, isi aturan, dan sanksi sejajar dengan jawaban acuan LLM.

---

## VI. Kesimpulan

Kami telah merancang dan mengimplementasikan sistem tanya jawab pasal UU ITE tanpa model AI berbasis prapemrosesan NLP, ekspansi sinonim kejahatan siber, *hybrid sparse retrieval* (Okapi BM25 + TF-IDF *Word/Char* via RRF), dan penyusunan jawaban ekstraktif berbasis TF-IDF. Sistem ini memenuhi batasan bebas model sekaligus menjaga keakuratan rujukan pasal UU ITE.

---

## Daftar Pustaka

[1] S. E. Robertson dan H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, hlm. 333–389, 2009.  
[2] G. V. Cormack, C. L. A. Clarke, dan S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," dalam *Proc. 32nd Int. ACM SIGIR Conf. Research and Development in Information Retrieval*, 2009, hlm. 758–759.  
[3] G. Salton dan C. Buckley, "Term-Weighting Approaches in Automatic Text Retrieval," *Information Processing & Management*, vol. 24, no. 5, hlm. 513–523, 1988.
