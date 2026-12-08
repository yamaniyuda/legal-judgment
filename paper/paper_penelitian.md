# Perbandingan Skema Representasi Data dan Metode *Hybrid Retrieval* Berbasis *Cluster-Aware Weighting* untuk Rekomendasi Pasal UU ITE pada Kronologi Kasus Hukum Indonesia

## Abstrak
Penentuan pasal undang-undang yang relevan dari narasi kronologi kasus hukum merupakan tugas krusial dalam sistem pendukung keputusan hukum (*legal decision support system*), khususnya pada tindak pidana siber yang diatur dalam Undang-Undang Informasi dan Transaksi Elektronik (UU ITE). Tantangan utama dalam *statutory retrieval* di Indonesia terletak pada kesenjangan leksikal (*lexical gap*) antara bahasa kronologi perkara yang bersifat faktual/naratif dengan rumusan pasal yang normatif, serta banyaknya pasal turunan (ketentuan pidana dan prosedural) yang memiliki kemiripan kosakata tinggi dengan pasal delik inti. Penelitian ini membangun korpus lengkap **UU ITE** (UU No. 11 Tahun 2008 *jo.* UU No. 19 Tahun 2016 *jo.* UU No. 1 Tahun 2024), **UU PDP** lengkap (UU No. 27 Tahun 2022 Pasal 1–76), dan pasal **KUHP** terkait sebanyak **179 entri pasal**, serta **100 kasus uji multi-label**. Kami membandingkan tiga skema representasi teks pasal (`pasal_only`, `with_penjelasan`, dan `structured_delik`) serta enam metode *retrieval*: `BM25`, `TFIDF_Ngram`, `Dense_E5` (`intfloat/multilingual-e5-base`), `Hybrid_RRF`, `BM25_ClusterBoost`, dan `Hybrid_ClusterBoost`. Hasil eksperimen menunjukkan bahwa penambahan penjelasan pasal (`with_penjelasan`) meningkatkan performa seluruh metode secara konsisten dibandingkan `pasal_only`. Metode usulan **`Hybrid_ClusterBoost`** pada skema `with_penjelasan` mencapai **Recall@3 = 0,8242** dan **Recall@5 = 0,8725**, sementara **`BM25_ClusterBoost`** meraih **MRR = 0,8425** dan **Recall@5 = 0,8708** dengan latensi hanya **4,44 ms/query**. Pada skema `pasal_only`, **`Hybrid_ClusterBoost`** menjaga **Recall@3 = 0,7092** dan **Recall@5 = 0,8117** di tengah 179 pasal, jauh melampaui `Dense_E5` (`0,3000`) dan `BM25` (`0,5475`).

**Kata Kunci:** *Legal Information Retrieval*, UU ITE, BM25, TF-IDF N-gram, *Dense Embedding*, *Reciprocal Rank Fusion*, *Cluster-Aware Weighting*.

---

## 1. Pendahuluan
Pertumbuhan tindak pidana berbasis sistem elektronik di Indonesia menuntut mekanisme penelusuran pasal hukum yang cepat dan akurat bagi praktisi hukum, penyidik, maupun akademisi. Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik (UU ITE) yang telah mengalami dua kali perubahan—terakhir melalui **UU Nomor 1 Tahun 2024**—mengatur spektrum norma yang luas, mulai dari ketentuan umum, transaksi elektronik, perbuatan yang dilarang (Pasal 27–37), hingga ketentuan pidana (Pasal 45–52).

Dalam praktiknya, sistem pencarian pasal berbasis kata kunci murni sering gagal menemukan pasal yang tepat dari kronologi kasus karena dua faktor:
1. **Kesenjangan Leksikal dan Morfologis**: Kronologi kasus menggunakan istilah sehari-hari atau faktual (misalnya *judi online*, *phishing*, *doxing*, *video asusila*), sedangkan bunyi pasal menggunakan istilah normatif (*muatan perjudian*, *menerobos sistem pengamanan*, *mengungkapkan data pribadi*, *melanggar kesusilaan*).
2. **Kebisingan Pasal Sanksi dan Prosedural (*Penalty Distractor Problem*)**: Dalam UU ITE, pasal-pasal pada Bab XI (Ketentuan Pidana, Pasal 45–52) mengulang frasa yang hampir identik dengan Bab VII (Perbuatan yang Dilarang, Pasal 27–37). Akibatnya, mesin pencari konvensional kerap menempatkan pasal sanksi atau penyidikan di peringkat teratas dan menggeser pasal delik substantif yang menjadi dasar dakwaan.

Penelitian ini menjawab tantangan tersebut melalui:
- Penyusunan korpus komprehensif **179 entri pasal** yang mencakup seluruh pasal UU ITE (Pasal 1–54 beserta pasal sisipan revisi 2016 dan 2024), seluruh pasal UU PDP (UU No. 27 Tahun 2022 Pasal 1–76), serta 16 pasal KUHP terkait kejahatan siber dan pidana umum.
- Pengumpulan **100 kasus uji multi-label** (`CASE_001`–`CASE_100`) yang memadukan kasus terkurasi dan kasus nyata hasil *scraping* dari Antara News.
- Evaluasi sistematis terhadap **3 skema representasi data** (`pasal_only`, `with_penjelasan`, `structured_delik`) dan **6 pendekatan retrieval** termasuk penggabungan *Reciprocal Rank Fusion* (RRF) dan *Cluster-Aware Weighting*.

---

## 2. Tinjauan Pustaka
Pendekatan klasik dalam *Information Retrieval* (IR) mengandalkan pencocokan leksikal seperti **Okapi BM25** (Robertson & Zaragoza, 2009) dan pembobotan **TF-IDF**. Pada bahasa bermorfologi kaya seperti bahasa Indonesia, penggunaan *character n-gram* membantu menangkap kemiripan akar kata lintas imbuhan (mis. *meretas*–*peretasan*, *memalsukan*–*pemalsuan*).

Di sisi lain, *Dense Vector Retrieval* berbasis arsitektur Transformer seperti **Multilingual E5** (`intfloat/multilingual-e5-base`, Wang et al., 2024) memetakan kueri dan dokumen ke ruang vektor berdimensi padat sehingga mampu menangkap kesamaan semantik tanpa kecocokan kata persis. Untuk menggabungkan keunggulan presisi leksikal dan pemahaman semantik, **Reciprocal Rank Fusion (RRF)** (Cormack et al., 2009) banyak digunakan karena bersifat *scale-invariant* terhadap perbedaan distribusi skor antar model.

---

## 3. Metodologi Penelitian

### 3.1 Arsitektur dan Struktur Perangkat Lunak
Sistem dirancang secara modular agar setiap model *retrieval* terpisah dan mudah direproduksi:
- `src/data_loader.py`: Pemuatan data JSON, klasifikasi klaster pasal (`classify_pasal_cluster`), dan pembangun skema teks (`build_passages`).
- `src/models/bm25_retriever.py`: Implementasi `BM25Retriever` ($k_1 = 1{,}5$, $b = 0{,}75$) dengan penghapusan *stopword* hukum Indonesia (`setiap`, `orang`, `barang`, `siapa`, dll.).
- `src/models/tfidf_retriever.py`: Implementasi `TFIDFRetriever` yang menggabungkan TF-IDF *word n-gram* (1–2) dan *character n-gram* `char_wb` (3–5) dengan *cosine similarity*.
- `src/models/dense_e5.py`: Implementasi `DenseE5Retriever` menggunakan `intfloat/multilingual-e5-base` dengan prefiks asimetris `query:` dan `passage:`.
- `src/models/hybrid_rrf.py`: Implementasi `HybridRRFRetriever` menggunakan RRF ($k = 60$) berbobot serta fitur *cluster-aware weighting*.
- `src/metrics.py`: Perhitungan metrik evaluasi multi-label **Recall@3**, **Recall@5**, **MRR**, dan **NDCG@5**.

### 3.2 Dataset Korpus dan Kasus Uji
1. **Korpus Pasal (`data/pasal_corpus.json`)**:
   Seluruh teks UU No. 11/2008, UU No. 19/2016, UU No. 1/2024, serta **UU No. 27 Tahun 2022 (UU PDP)** diekstraksi dari dokumen resmi JDIH/BPK (`peraturan.bpk.go.id`), dibersihkan dari artefak OCR, dan disusun menjadi **91 entri UU ITE**, **72 entri UU PDP** (Pasal 1–76 dengan pemecahan ayat pada Pasal 65, 67, 68), serta **16 entri KUHP** terkait—total **179 entri pasal**.
2. **Kasus Uji (`data/test_cases.json`)**:
   Terdiri atas **100 kasus uji multi-label** (`CASE_001`–`CASE_100`): gabungan kasus terkurasi dan puluhan kasus nyata hasil *scraping* pemberitaan putusan pengadilan serta pengungkapan perkara siber dari Antara News (meliputi kasus kesusilaan, judi *online*, pencemaran nama baik, pemerasan/*sextortion*, hoaks transaksi/opsi biner, ujaran kebencian SARA, hoaks kerusuhan, pengancaman siber, akses ilegal perbankan/*skimming* ATM/WhatsApp, intersepsi ilegal, perusakan CCTV/video, penyediaan APK *phishing*, hingga manipulasi data otentik dan pelanggaran data pribadi). Kronologi disusun faktual tanpa mencantumkan nomor pasal agar tidak terjadi kebocoran label (*label leakage*).

### 3.3 Skema Representasi Data
Setiap pasal direpresentasikan dalam tiga skema eksperimen:
1. **`pasal_only`**: Hanya menggunakan teks normatif `bunyi_pasal`.
2. **`with_penjelasan`**: Menggabungkan `kategori`, `nomor_pasal`, `ayat`, `bunyi_pasal`, dan `penjelasan_pasal`.
3. **`structured_delik`**: Menambahkan label klaster norma hukum (`Jenis Norma`, `Topik Hukum`, `Undang-Undang`, `Rumusan Pasal`, dan `Konteks & Penjelasan`).

### 3.4 *Cluster-Aware Weighting*
Berdasarkan klaster fungsional hukum pada `classify_pasal_cluster`, setiap pasal dikelompokkan menjadi:
- `delik_substantif` (Pasal 27–37 UU ITE, Pasal 65–66 UU PDP, dan KUHP) dengan bobot $w_c = 2{,}0$;
- `sanksi_pidana` (Pasal 45–52 UU ITE dan Pasal 67–73 UU PDP) dengan bobot $w_c = 0{,}4$;
- `ketentuan_umum` (Pasal 1–26, 38–44, 53–54 UU ITE serta Pasal 1–64, 74–76 UU PDP) dengan bobot $w_c = 0{,}3$.

Skor RRF gabungan untuk dokumen $d$ dirumuskan sebagai:
$$\text{Score}_{\text{Hybrid-CB}}(d) = w_{c(d)} \sum_{m \in M} \frac{\alpha_m}{k + r_m(d)}$$
dengan $M = \{\text{BM25}, \text{TFIDF}, \text{Dense\_E5}\}$, bobot model $\alpha = [1{,}0; 1{,}2; 1{,}0]$, dan $k = 60$.

---

## 4. Hasil dan Pembahasan

Seluruh eksperimen dijalankan pada **179 pasal** dan **100 kasus uji** menggunakan GPU NVIDIA GeForce RTX 3050 (`results/hasil_evaluasi_retrieval.csv`). Ringkasan hasil disajikan pada Tabel 1 dan visualisasi grafik pada `results/charts/`.

### Tabel 1. Perbandingan Performa Retrieval pada Tiga Skema Representasi Data

| Skema Data | Metode | Recall@3 | Recall@5 | MRR | NDCG@5 | Latensi (ms) |
|---|---|---:|---:|---:|---:|---:|
| `pasal_only` | `BM25` | 0,5475 | 0,6425 | 0,6474 | 0,5835 | 2,57 |
| `pasal_only` | `TFIDF_Ngram` | 0,6358 | 0,6992 | 0,7022 | 0,6381 | 7,48 |
| `pasal_only` | `Dense_E5` | 0,3000 | 0,4283 | 0,3107 | 0,2902 | 29,73 |
| `pasal_only` | `Hybrid_RRF` | 0,6725 | 0,7292 | 0,7353 | 0,6774 | 40,19 |
| `pasal_only` | `BM25_ClusterBoost` | 0,6908 | 0,7567 | 0,7221 | 0,6808 | 2,80 |
| `pasal_only` | **`Hybrid_ClusterBoost`** | **0,7092** | **0,8117** | **0,8023** | **0,7450** | 40,23 |
| `with_penjelasan` | `BM25` | 0,7825 | 0,8308 | 0,8254 | 0,7788 | 4,17 |
| `with_penjelasan` | `TFIDF_Ngram` | 0,8058 | 0,8692 | 0,8406 | **0,8077** | 12,78 |
| `with_penjelasan` | `Dense_E5` | 0,6333 | 0,7283 | 0,6783 | 0,6356 | 31,45 |
| `with_penjelasan` | `Hybrid_RRF` | 0,8025 | 0,8542 | 0,8134 | 0,7849 | 48,89 |
| `with_penjelasan` | `BM25_ClusterBoost` | 0,8092 | 0,8708 | **0,8425** | 0,8074 | 4,44 |
| `with_penjelasan` | **`Hybrid_ClusterBoost`** | **0,8242** | **0,8725** | 0,8261 | 0,8055 | 48,90 |
| `structured_delik` | `BM25` | 0,7692 | 0,8158 | 0,8173 | 0,7642 | 6,05 |
| `structured_delik` | `TFIDF_Ngram` | 0,8008 | 0,8742 | 0,8415 | **0,8063** | 16,13 |
| `structured_delik` | `Dense_E5` | 0,6117 | 0,6950 | 0,6563 | 0,6112 | 39,95 |
| `structured_delik` | `Hybrid_RRF` | 0,7958 | 0,8458 | 0,8127 | 0,7779 | 62,71 |
| `structured_delik` | `BM25_ClusterBoost` | **0,8092** | 0,8608 | **0,8425** | 0,8007 | 6,40 |
| `structured_delik` | **`Hybrid_ClusterBoost`** | 0,8075 | **0,8792** | 0,8264 | 0,8057 | 62,89 |

### Pembahasan Temuan Utama
1. **Ketahanan Terhadap Skala Korpus (99 → 179 Pasal):** Ketika korpus diperluas dengan puluhan pasal administratif UU PDP dan pasal KUHP tambahan, performa `Dense_E5` pada `pasal_only` turun tajam menjadi `0,3000` (`Recall@3`), sedangkan **`Hybrid_ClusterBoost`** tetap tangguh pada **`0,7092`** (`Recall@3`) dan **`0,8117`** (`Recall@5`).
2. **Dampak Representasi Penjelasan Pasal:** Skema `with_penjelasan` meningkatkan seluruh metode secara drastis, mendorong `Hybrid_ClusterBoost` ke **Recall@3 = 0,8242** dan **Recall@5 = 0,8725**.
3. **Efisiensi vs Akurasi untuk Pengambilan Keputusan:** `BM25_ClusterBoost` mencapai **MRR = 0,8425** dan **Recall@5 = 0,8708** hanya dalam **4,44 ms/query** (~11× lebih cepat daripada `Hybrid_ClusterBoost`), menjadikannya pilihan ideal untuk sistem *real-time* ringan.

---

## 5. Analisis Kesalahan dan Keterbatasan
Berdasarkan catatan `results/error_analysis_hybrid.csv` pada skema terbaik (`with_penjelasan`), **77 dari 100 kasus (77,0%)** memperoleh `Recall@5 = 1,0000`, **21 kasus** memperoleh sebagian pasal di Top-5, dan hanya **2 kasus** yang meleset di Top-5. Sebagian besar error terjadi pada kasus multi-label kompleks (3–4 pasal) atau kemiripan redaksi antar-ayat Pasal 30 UU ITE serta antara KUHP dan UU ITE.

---

## 6. Kesimpulan dan Saran
Penelitian ini membuktikan bahwa kombinasi representasi `with_penjelasan` dengan **`Hybrid_ClusterBoost`** maupun **`BM25_ClusterBoost`** mampu mempertahankan akurasi tinggi (**Recall@5 = 0,8725**, **Recall@3 = 0,8242**, **MRR = 0,8425**) meskipun ukuran korpus hampir berlipat ganda menjadi **179 pasal** lintas tiga undang-undang (UU ITE, UU PDP, dan KUHP) pada **100 kasus uji**.

---

## Daftar Pustaka
1. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. *Proceedings of SIGIR*, 758–759.
2. Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
3. Wang, L., et al. (2024). Multilingual E5 Text Embeddings: A Technical Report. *arXiv preprint arXiv:2402.05672*.
4. Republik Indonesia. (2008). *Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik*.
5. Republik Indonesia. (2016). *Undang-Undang Nomor 19 Tahun 2016 tentang Perubahan atas UU Nomor 11 Tahun 2008 tentang ITE*.
6. Republik Indonesia. (2024). *Undang-Undang Nomor 1 Tahun 2024 tentang Perubahan Kedua atas UU Nomor 11 Tahun 2008 tentang ITE*.
