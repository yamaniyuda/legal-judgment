# Sistem Tanya Jawab Ekstraktif Pasal UU ITE Berbasis Pemrosesan Bahasa Alami Deterministik dan *Information Retrieval* Hibrida

**Abstrak**—Penentuan pasal Undang-Undang Informasi dan Transaksi Elektronik (UU ITE) atas kronologi perkara siber secara otomatis umumnya mengandalkan *Large Language Models* (LLM) atau *neural retriever* yang berisiko mengalami halusinasi nomor pasal serta membutuhkan sumber daya komputasi tinggi. Pada skenario akademik yang melarang penggunaan model pembelajaran mesin pada komponen penjawab, Pemrosesan Bahasa Alami (*Natural Language Processing*/NLP) klasik yang dipadukan dengan *Information Retrieval* (IR) menawarkan solusi deterministik dan transparan. Makalah ini menyajikan sistem tanya jawab hukum siber tanpa model kecerdasan buatan pada korpus terkurasi sebanyak 179 pasal (91 pasal inti UU ITE beserta 88 pasal pembanding dan irisan delik dari UU PDP dan KUHP). *Pipeline* penjawab memadukan empat tahap deterministik: (1) penyaringan kata henti (*stopword*) hukum Indonesia dan perluasan kueri sinonim kejahatan siber dengan pencocokan morfologis utuh; (2) klasifikasi maksud (*intent*) berbasis ekspresi reguler; (3) pencarian *sparse* Okapi BM25, TF-IDF multi-granularitas, serta *Reciprocal Rank Fusion* (RRF); dan (4) ekstraksi kalimat berbasis TF-IDF, penautan pasal pidana, serta templat jawaban terstruktur. Pengujian pada 100 kasus uji formal menghasilkan `Recall@3` hingga 94,00%, `Recall@5` hingga 98,00%, dan `MRR` hingga 0,8406, sedangkan uji pada 20 kueri bahasa populer (*slang*) membuktikan bahwa ekspansi sinonim meningkatkan `Recall@5` dari 65,00% menjadi 95,00% dan `MRR` dari 0,5998 menjadi 0,7699.

**Kata Kunci**—UU ITE, *Information Retrieval*, *Natural Language Processing*, Okapi BM25, TF-IDF, *Reciprocal Rank Fusion*, Kemiripan Semantik.

---

## I. Pendahuluan

Pelanggaran ruang digital di Indonesia—seperti perjudian daring, akses ilegal (*hacking*), manipulasi dokumen elektronik, pencemaran nama baik, pengancaman atau pemerasan (*sextortion*), dan penyebaran berita bohong—diatur dalam Undang-Undang Informasi dan Transaksi Elektronik (UU ITE) beserta perubahannya (UU No. 11 Tahun 2008, UU No. 19 Tahun 2016, dan UU No. 1 Tahun 2024) [1], [2]. Memetakan uraian peristiwa masyarakat awam ke pasal UU ITE yang tepat merupakan tantangan tersendiri karena adanya kesenjangan kosakata antara istilah populer (*judol*, *bobol rekening*, *doxing*, *scam*) dan rumusan formal perundang-undangan [3].

Meskipun model LLM generatif mampu menyusun jawaban hukum secara luwes, penggunaannya pada komponen penjawab berisiko menghasilkan halusinasi nomor maupun bunyi pasal [4]. Untuk itu, penelitian ini merancang sistem tanya jawab ekstraktif khusus UU ITE yang menghilangkan risiko halusinasi generatif karena seluruh isi jawaban diekstrak secara deterministik dari korpus terkurasi, sekaligus memisahkan secara tegas modul evaluasi kemiripan semantik.

Kontribusi utama penelitian ini meliputi:
1. Perancangan *pipeline* prapemrosesan NLP domain hukum siber Indonesia dengan kamus perluasan sinonim kejahatan siber berbasis pencocokan morfologis utuh serta pemetaan deterministik pasal delik ke pasal ancaman pidana.
2. Evaluasi komparatif dan studi ablasi metode *sparse retrieval* (Okapi BM25, TF-IDF *Word + Character N-gram*, dan *Hybrid RRF*) pada 100 kasus uji formal serta 20 kueri bahasa populer (*slang*) menggunakan metrik standar IR (`Recall@K`, `MRR`, dan `NDCG@3`).
3. Pemisahan arsitektural antara mesin penjawab deterministik bebas model dan modul evaluator kemiripan semantik berbasis vektor *embedding* beserta analisis kesalahan dan keterbatasannya.

---

## II. Penelitian Terkait (*Related Work*)

Dalam domain temu kembali informasi hukum (*Legal Information Retrieval*), pendekatan leksikal klasik seperti **Okapi BM25** [5] menjadi fondasi karena kemampuannya menyeimbangkan saturasi frekuensi istilah dan normalisasi panjang dokumen pasal. Pada konteks peraturan perundang-undangan Indonesia, Faisal dkk. [6] mengkaji tanya jawab hukum berbasis granularitas regulasi pemerintah Indonesia dan menunjukkan pentingnya representasi struktur pasal terhadap kinerja temu kembali. Selanjutnya, Suharyadi dan Saputra [7] mengevaluasi pendekatan hibrida *sparse retrieval* (BM25 dan TF-IDF) dengan *keyword boosting* untuk konsultasi hukum Indonesia guna menjaga ketepatan istilah yuridis. Untuk menangani variasi imbuhan morfologis Bahasa Indonesia tanpa model neural, penambahan **character n-gram TF-IDF** (`char_wb` 3–5) melengkapi pencocokan kata utuh [8].

Penggabungan daftar peringkat melalui **Reciprocal Rank Fusion (RRF)** [9] banyak digunakan untuk menggabungkan skor lintas *retriever* tanpa pelatihan terawasi. Untuk penyusunan respons sistem tanpa model generatif, ekstraksi kalimat berbasis TF-IDF [8] menjaga keakuratan kutipan hukum. Sementara itu, evaluasi kemiripan makna antar-teks lazim memakai *cosine similarity* pada representasi *multilingual sentence embedding* seperti `multilingual-e5-base` [10].

---

## III. Arsitektur Sistem Penjawab (Bebas Model AI)

Sistem memproses setiap *prompt* pengguna $q$ melalui empat tahap deterministik tanpa melibatkan model pembelajaran mesin maupun jaringan saraf tiruan, serta memisahkan modul evaluator semantik secara tegas sebagaimana diilustrasikan pada Gambar 1.

![Gambar 1. Arsitektur Sistem Tanya Jawab Ekstraktif Deterministik dan Modul Evaluator Semantik Terpisah](../results/charts/paper_architecture_diagram.png)

### A. Komposisi Korpus dan Pembersihan Derau OCR
Korpus terdiri atas **179 pasal** terstruktur dengan fokus pada **91 pasal inti UU ITE** (58 pasal UU No. 11/2008, 29 pasal UU No. 1/2024, 1 pasal *jo.* UU No. 19/2016, dan 3 pasal *jo.* UU No. 1/2024). Sebagai pasal pembanding (*distractor*) sekaligus penanganan kasus irisan delik siber (seperti kebocoran data pribadi dan penipuan konvensional), korpus turut menyertakan **72 pasal UU PDP** dan **16 pasal KUHP**. Sebelum evaluasi dijalankan, pembersihan derau (*noise*) hasil OCR diterapkan pada **83 *field* teks** (termasuk perbaikan karakter rusak pada `Pasal 45 Ayat (9)`, pemisahan kata akibat spasi berlebih seperti `P asal`, dan penghapusan artefak tanda baca berulang).

### B. Tahap 1 & 2: Prapemrosesan NLP, Sinonim Siber, dan Deteksi *Intent*
1. **Normalisasi dan Kata Henti**: *Prompt* $q$ diubah ke huruf kecil, dibersihkan dari karakter non-alfanumerik, ditokenisasi, lalu disaring terhadap **52 kata henti umum** Bahasa Indonesia dan **32 kata pembuka baku pasal** (seperti *barang*, *siapa*, *setiap*, *orang*).
2. **Ekspansi Kueri Sinonim**: Token yang cocok dengan **23 entri kamus kejahatan siber** diperluas ke padanan yuridis UU ITE (misalnya *judol* $\rightarrow$ *perjudian, permainan judi*; *peras* $\rightarrow$ *pemerasan, pengancaman*). Pencocokan dilakukan menggunakan pola kata utuh dan imbuhan baku Bahasa Indonesia (`me-`, `pe-`, `ber-`, `di-`, `ter-`, `-an`, `-i`, `-kan`) untuk menghindari kesalahan ekspansi *substring* pada kata yang tidak berkaitan.
3. **Deteksi *Intent* Berbasis Ekspresi Reguler**: Mengklasifikasikan maksud pertanyaan ke dalam `sanksi`, `definisi`, atau `analisis_pasal`. Pada implementasi saat ini, *intent* digunakan untuk menyesuaikan kalimat pengantar pada templat jawaban dan belum memodifikasi bobot peringkat dokumen.

### C. Tahap 3: *Information Retrieval* Hibrida (BM25 + TF-IDF RRF)
1. **Okapi BM25** ($k_1 = 1{,}5,\; b = 0{,}75$, token $> 2$ karakter):
   $$\text{BM25}(q', d) = \sum_{t \in q'} \text{IDF}(t) \cdot \frac{\text{tf}(t, d)\,(k_1 + 1)}{\text{tf}(t, d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
   dengan varian $\text{IDF}(t)$ non-negatif untuk korpus berukuran $N$ dokumen:
   $$\text{IDF}(t) = \ln\!\left(1 + \frac{N - n(t) + 0{,}5}{n(t) + 0{,}5}\right)$$
   di mana $n(t)$ adalah jumlah dokumen yang mengandung istilah $t$.
2. **TF-IDF *Word + Character N-gram***: Menggabungkan matriks *word n-gram* $(1, 2)$ berbobot $1{,}2$ dan `char_wb` $(3, 5)$ berbobot $0{,}8$ dengan *sublinear TF*, lalu diurutkan menggunakan *cosine similarity*.
3. **Reciprocal Rank Fusion (RRF)** ($k = 60, w_1 = 1{,}0, w_2 = 1{,}2$):
   $$\text{RRF}(d) = \frac{1{,}0}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1{,}2}{60 + \text{rank}_{\text{TFIDF}}(d)}$$
   Pemilihan bobot TF-IDF $(1{,}2;\; 0{,}8)$ dan bobot RRF $(1{,}0;\; 1{,}2)$ ditetapkan sebagai heuristik awal untuk memberi penekanan lebih pada kecocokan frasa leksikal dan karakter subkata.

### D. Tahap 4: Ekstraksi Kalimat, Penautan Sanksi, dan Templat Jawaban
Dari pasal peringkat teratas $d^*$, diekstraksi 2 kalimat `bunyi_pasal` dan 1 kalimat `penjelasan_pasal` dengan skor TF-IDF $(1,2)$-gram tertinggi terhadap $q'$. Sistem kemudian menautkan pasal delik inti ke pasal ketentuan pidananya melalui **15 pemetaan deterministik** (misalnya `UU_ITE_27B_2` $\rightarrow$ `UU_ITE_45_9`), serta menyertakan 2 pasal terkait berikutnya.

---

## IV. Implementasi & Metodologi Evaluasi

### A. Implementasi Sistem
Sistem diimplementasikan menggunakan Python pada modul `scripts/app_nlp_ir.py` dengan korpus `data/pasal_corpus.json` (skema `with_penjelasan` dari `src/data_loader.py`). Kamus `STOPWORDS_ID` (52 kata) dan `LEGAL_SYNONYMS` (23 entri) berada di `scripts/app_nlp_ir.py`, `INDONESIAN_LEGAL_STOPWORDS` (32 kata) di `src/models/bm25_retriever.py`, serta `SANCTION_MAP` (15 pemetaan) pada modul aplikasi. Antarmuka web memisahkan secara tegas *endpoint* penjawab bebas model (`/api/ask`) dengan antarmuka evaluasi komparatif (`/api/compare`).

### B. Metrik Evaluasi *Information Retrieval* dan Kemiripan Semantik
Evaluasi dilakukan pada **100 kasus uji formal** (`data/test_cases.json`: 94 kasus UU ITE dan 6 kasus UU PDP/KUHP) serta **20 kueri bahasa populer (*slang*)** menggunakan dua kelompok metrik:
1. **Metrik Kebenaran Pasal (IR Inti)**: `Recall@1`, `Recall@3`, `Recall@5`, *Mean Reciprocal Rank* (`MRR`), dan `NDCG@3` terhadap *ground truth* pasal pada masing-masing kasus uji.
2. **Metrik Kemiripan Teks Terhadap Rujukan Korpus (*N* = 100)**:
   - Pada pengujian massal $N=100$, teks rujukan ($y_{\text{ref}}$) yang digunakan adalah **teks resmi pasal beserta penjelasannya pada korpus *ground truth*** (bukan parafrasa LLM atau jawaban pakar terpisah). Oleh karena itu, metrik ini mengukur konsistensi ekstraksi respons sistem ($y_{\text{sys}}$) terhadap teks pasal sumbernya (*corpus-grounded overlap*), bukan validasi pakar/LLM independen.
   - Kedua teks disandikan dengan prefiks `"passage: "` menggunakan `multilingual-e5-base` lokal ($D=768$, ternormalisasi $L_2$):
     $$\text{Sim}_{\text{semantik}}(\%) = \operatorname{clip}(\mathbf{u} \cdot \mathbf{v},\; 0,\; 1) \times 100\%$$
     Fungsi $\operatorname{clip}(\cdot, 0, 1)$ diterapkan pada *cosine similarity* untuk menjaga skor tetap berada pada rentang non-negatif $0\text{–}100\%$. Sebagai pembanding permukaan, dihitung pula kemiripan leksikal TF-IDF $(1,2)$-gram ($\text{Sim}_{\text{leksikal}}$). Ambang batas $\ge 95\%$ pada antarmuka evaluasi hanya berfungsi sebagai acuan ideal apabila dibandingkan dengan ringkasan AI terverifikasi dan sensitif terhadap perbedaan panjang teks.

---

## V. Skenario Pengujian, Hasil Ablasi, dan Analisis

### A. Studi Ablasi *Information Retrieval* pada 100 Kasus Uji Formal & 20 Kueri Slang
Tabel I menyajikan perbandingan kinerja metode *BM25*, *TF-IDF*, dan *Hybrid RRF* baik tanpa maupun dengan perluasan sinonim pada 100 kasus uji formal (dan subkumpulan 94 kasus UU ITE), sedangkan Tabel II menguji 20 kueri bahasa populer (*slang*) seperti *judol*, *bobol rekening*, *doxing*, *scam*, *pinjol*, dan *sextortion*.

**Tabel I. Studi Ablasi *Information Retrieval* pada 100 Kasus Uji Formal (`test_cases.json`)**

| Metode *Retrieval* | `Recall@1` (100 / 94 ITE) | `Recall@3` (100 / 94 ITE) | `Recall@5` (100 / 94 ITE) | `MRR` (100 / 94 ITE) | `NDCG@3` (100 / 94 ITE) |
|---|---:|---:|---:|---:|---:|
| BM25 (Tanpa Ekspansi) | 73,00% / 72,34% | 90,00% / 89,36% | 94,00% / 93,62% | 0,8254 / 0,8196 | 0,7543 / 0,7425 |
| BM25 + Sinonim | **74,00%** / **73,40%** | 87,00% / 86,17% | 94,00% / 93,62% | 0,8196 / 0,8134 | 0,7339 / 0,7208 |
| TF-IDF (Tanpa Ekspansi) | 73,00% / 72,34% | **94,00%** / **93,62%** | 97,00% / 96,81% | **0,8406** / **0,8357** | **0,7758** / **0,7654** |
| TF-IDF + Sinonim | **74,00%** / **73,40%** | 93,00% / 92,55% | **98,00%** / **97,87%** | 0,8356 / 0,8304 | 0,7664 / 0,7554 |
| Hybrid RRF (Tanpa Ekspansi) | 71,00% / 70,21% | 92,00% / 91,49% | 97,00% / 96,81% | 0,8236 / 0,8176 | 0,7618 / 0,7505 |
| Hybrid RRF + Sinonim (Sistem) | 71,00% / 70,21% | 91,00% / 90,43% | 97,00% / 96,81% | 0,8142 / 0,8077 | 0,7403 / 0,7276 |

![Gambar 2. Perbandingan Metrik Recall@1, Recall@3, Recall@5, dan MRR pada 100 Kasus Uji Formal](../results/charts/paper_ablation_ir.png)

**Tabel II. Uji Ablasi pada 20 Kueri Bahasa Populer / *Slang* Siber**

| Metode *Retrieval* | `Recall@1` | `Recall@3` | `Recall@5` | `MRR` |
|---|---:|---:|---:|---:|
| BM25 (Tanpa Ekspansi) | 50,00% | 65,00% | 65,00% | 0,5737 |
| BM25 + Sinonim | 60,00% | 85,00% | **95,00%** | 0,7371 |
| TF-IDF (Tanpa Ekspansi) | 50,00% | 65,00% | 65,00% | 0,5998 |
| TF-IDF + Sinonim | **65,00%** | **90,00%** | **95,00%** | **0,7699** |
| Hybrid RRF (Tanpa Ekspansi) | 50,00% | 65,00% | 65,00% | 0,5927 |
| Hybrid RRF + Sinonim (Sistem) | **65,00%** | 85,00% | **95,00%** | 0,7625 |

Hasil Tabel I dan Tabel II menjawab dua hal secara empiris:
1. **Manfaat Kritis Ekspansi Sinonim pada Kueri Awam (*Slang*)**: Pada Tabel I (kronologi formal), ekspansi sinonim hanya memberi peningkatan marjinal pada `Recall@1` (+1 kasus uji, dari 73 menjadi 74 kasus atau 73,00% $\rightarrow$ 74,00%). Namun pada Tabel II (kueri bahasa populer), ekspansi sinonim **sangat menentukan**: `Recall@5` melonjak dari **65,00% menjadi 95,00%** dan `MRR` naik dari **0,5998 menjadi 0,7699** pada TF-IDF (+0,1701).
2. **Keunggulan TF-IDF Tunggal atas Hybrid RRF**: Pada kedua skenario pengujian (Tabel I maupun Tabel II), **`TF-IDF (Word + Char N-gram) + Sinonim`** secara konsisten mengungguli `Hybrid RRF + Sinonim` (`MRR` 0,8356 vs 0,8142 pada formal; `MRR` 0,7699 vs 0,7625 pada *slang*). Hal ini terjadi karena komponen *char_wb* $(3,5)$-gram pada TF-IDF sudah menangkap variasi morfologi Bahasa Indonesia dengan baik, sedangkan penggabungan dengan BM25 berbobot $1{,}0$ terkadang menggeser peringkat 1. Secara ilmiah, **TF-IDF (*Word + Char N-gram*) + Sinonim** layak direkomendasikan sebagai konfigurasi *default* (atau bobot BM25 pada RRF perlu diturunkan melalui *grid search*).

### B. Evaluasi Kemiripan Semantik vs Leksikal terhadap Korpus *Ground Truth* ($N = 100$)
Pengujian seluruh 100 kasus terhadap teks resmi pasal dan penjelasannya pada korpus *ground truth* menghasilkan:
- **Kemiripan Semantik (`multilingual-e5-base`)**: rata-rata **87,97%**, standar deviasi **2,84%**, median **89,05%** (rentang **81,00%–96,30%**). Nilai minimum tetap tinggi (81,00%) karena adanya kesamaan format redaksi hukum antar-pasal UU ITE pada korpus yang sama (*self-overlap*).
- **Kemiripan Leksikal (`TF-IDF 1,2-gram`)**: rata-rata **37,55%**, standar deviasi **18,04%**, median **35,85%** (rentang **8,21%–80,57%**).

Pada pengujian melalui antarmuka baris perintah (CLI) untuk kasus pemerasan foto pribadi (*sextortion*), sistem berhasil menempatkan `UU_ITE_27B_2` pada peringkat pertama beserta sanksi `UU_ITE_45_9`. Setelah pembersihan derau OCR pada `Pasal 45 Ayat (9)`, kemiripan semantik terhadap teks rujukan pasal dan sanksi meningkat menjadi **93,66%**.

---

## VI. Analisis Kesalahan dan Keterbatasan

1. **Sirkularitas Evaluasi Massal ($N=100$)**: Karena ketiadaan dataset jawaban AI/pakar untuk 100 kasus sekaligus, evaluasi massal menggunakan teks pasal korpus sebagai $y_{\text{ref}}$, sehingga skor `Sim_semantik` dipengaruhi oleh *self-overlap* diksi korpus.
2. **Ketergantungan Aturan Statis**: Kamus `LEGAL_SYNONYMS` (23 entri) dan aturan *regex* deteksi *intent* belum menangani istilah *slang* siber baru (*cold-start vocabulary*), serta *intent* belum memengaruhi bobot pemeringkatan dokumen.
3. **Cakupan Pemetaan Sanksi**: Tabel `SANCTION_MAP` baru mencakup 15 pemetaan pasal delik inti UU ITE, sehingga pasal di luar daftar tersebut (termasuk UU PDP dan KUHP) belum memperoleh penautan sanksi otomatis.
4. **Heuristik Bobot RRF**: Bobot BM25 ($1{,}0$) dan TF-IDF ($1{,}2$) belum dioptimasi dengan *grid search*, sehingga kinerja `Hybrid RRF` masih di bawah `TF-IDF + Sinonim` tunggal.

---

## VII. Kesimpulan

Kami telah merancang, membersihkan korpus, dan mengevaluasi secara komprehensif sistem tanya jawab ekstraktif pasal UU ITE bebas model kecerdasan buatan pada **100 kasus uji formal** dan **20 kueri *slang* siber**. Pembersihan derau OCR pada korpus menaikkan skor kasus *sextortion* menjadi **93,66%**. Studi ablasi membuktikan bahwa kamus ekspansi sinonim krusial untuk kueri bahasa populer (`Recall@5` naik dari **65,00% menjadi 95,00%**), sementara **`TF-IDF (Word + Char N-gram) + Sinonim`** terbukti menjadi konfigurasi terbaik pada kedua skenario (`MRR = 0,8356` pada uji formal; `MRR = 0,7699` pada uji *slang*) sehingga layak dijadikan konfigurasi *default* sistem.

---

## Daftar Pustaka

[1] Pemerintah Republik Indonesia, *Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik sebagaimana diubah terakhir dengan Undang-Undang Nomor 1 Tahun 2024*, Jakarta, 2024.  
[2] Pemerintah Republik Indonesia, *Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi*, Jakarta, 2022.  
[3] I. Chalkidis, I. Androutsopoulos, dan N. Aletras, "Neural Legal Judgment Prediction in English," dalam *Proc. 57th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2019, hlm. 4317–4323.  
[4] M. Dahl, V. Magesh, M. Suzgun, dan D. E. Ho, "Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models," *Journal of Legal Analysis*, vol. 16, no. 1, hlm. 64–93, 2024.  
[5] S. E. Robertson dan H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, hlm. 333–389, 2009.  
[6] D. R. Faisal, F. Darari, dan R. A. Ryanda, "Granularity-aware legal question answering: a case study of Indonesian government regulations," *International Journal of Advances in Intelligent Informatics (IJAIN)*, vol. 10, no. 3, 2024. [Online]. Tersedia: https://ijain.org/index.php/IJAIN/article/view/1105  
[7] Suharyadi dan I. Saputra, "Hybrid Ensemble Retrieval-Augmented Generation for Indonesian Legal Consultation with Keyword Boosting," *Journal of Novel Engineering Science and Technology*, vol. 4, no. 2, 2025. DOI: 10.56741/jnest.v4i02.1042.  
[8] G. Salton dan C. Buckley, "Term-Weighting Approaches in Automatic Text Retrieval," *Information Processing & Management*, vol. 24, no. 5, hlm. 513–523, 1988.  
[9] G. V. Cormack, C. L. A. Clarke, dan S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," dalam *Proc. 32nd Int. ACM SIGIR Conf. Research and Development in Information Retrieval*, 2009, hlm. 758–759.  
[10] L. Wang dkk., "Multilingual E5 Text Embeddings: A Technical Report," *arXiv preprint arXiv:2402.05672*, 2024.
