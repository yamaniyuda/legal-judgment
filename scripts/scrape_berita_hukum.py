"""Skrip scraping, penyaringan anti-leakage, dan penambahan berita hukum dari AntaraNews ke dataset fine-tuning."""

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CASES_PATH, CORPUS_PATH, DATA_DIR

DATASET_PATH = DATA_DIR / "dataset_finetune.jsonl"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

DEFAULT_QUERIES = [
    "Pasal 30 UU ITE",
    "Pasal 32 UU ITE",
    "Pasal 35 UU ITE",
    "Pasal 33 UU ITE",
    "Pasal 27 ayat 2 UU ITE",
    "Pasal 27 ayat 1 UU ITE",
    "Pasal 27A UU ITE",
    "Pasal 27B UU ITE",
    "Pasal 28 ayat 1 UU ITE",
    "Pasal 28 ayat 2 UU ITE",
    "Pasal 28 ayat 3 UU ITE",
    "Pasal 29 UU ITE",
    "Pasal 65 UU PDP",
    "Pasal 67 UU PDP",
    "Pasal 378 KUHP penipuan online",
    "Pasal 372 KUHP penggelapan tersangka",
    "Pasal 362 KUHP pencurian tersangka",
    "Pasal 368 KUHP pemerasan tersangka",
    "Pasal 263 KUHP pemalsuan tersangka",
    "Pasal 303 KUHP judi online tersangka",
]


def fetch_html(url: str) -> str:
    """Mengunduh HTML halaman web dengan User-Agent browser."""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def get_search_links(query: str, max_pages: int = 2) -> list[str]:
    """Mengambil daftar URL artikel berita AntaraNews dari hasil pencarian."""
    links = []
    for page in range(1, max_pages + 1):
        q = urllib.parse.quote_plus(query)
        url = f"https://www.antaranews.com/search?q={q}&page={page}"
        try:
            html = fetch_html(url)
        except Exception as exc:
            print(f"Gagal mengambil pencarian {url}: {exc}")
            continue
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if re.match(r"^https://www\.antaranews\.com/berita/\d+/", href) and href not in links:
                links.append(href)
        time.sleep(0.3)
    return links


def extract_article(url: str) -> dict | None:
    """Mengekstrak judul dan isi teks bersih dari halaman berita AntaraNews."""
    try:
        html = fetch_html(url)
    except Exception:
        return None
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    body_div = soup.find("div", class_=re.compile(r"post-content|wrap__article-detail-content"))
    if not body_div:
        return None
    for tag in body_div.find_all(["script", "style", "aside"]):
        tag.decompose()
    paras = [
        p.get_text(" ", strip=True)
        for p in body_div.find_all(["p", "div"], recursive=False)
        if p.get_text(" ", strip=True)
        and not p.get_text(" ", strip=True).startswith(("Baca juga:", "Pewarta:"))
    ]
    text = "\n".join(paras) if paras else body_div.get_text("\n", strip=True)
    if len(text) < 250:
        return None
    return {"url": url, "title": title, "teks_asli": text}


def extract_pasals_strict(text: str, valid_ids: set[str]) -> list[str]:
    """Mengekstrak ID pasal UU ITE, UU PDP, dan KUHP yang disebut eksplisit dalam berita."""
    found = set()

    for m in re.finditer(r"Pasal\s+27\s*ayat\s*\(?\s*([1234])\s*\)?", text, re.I):
        ay = m.group(1)
        if ay in ("1", "2"):
            found.add(f"UU_ITE_27_{ay}")
        elif ay == "3":
            found.add("UU_ITE_27A")
        elif ay == "4":
            found.add("UU_ITE_27B_2")

    if re.search(r"Pasal\s+27\s*A\b", text, re.I):
        found.add("UU_ITE_27A")
    for m in re.finditer(r"Pasal\s+27\s*B\s*ayat\s*\(?\s*([12])\s*\)?", text, re.I):
        found.add(f"UU_ITE_27B_{m.group(1)}")
    for m in re.finditer(r"Pasal\s+28\s*ayat\s*\(?\s*([123])\s*\)?", text, re.I):
        found.add(f"UU_ITE_28_{m.group(1)}")

    if re.search(r"Pasal\s+29\b[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add("UU_ITE_29")
    for m in re.finditer(r"Pasal\s+30\s*(?:ayat\s*\(?\s*([123])\s*\)?)?[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add(f"UU_ITE_30_{m.group(1) or '1'}")
    for m in re.finditer(r"Pasal\s+32\s*(?:ayat\s*\(?\s*([123])\s*\)?)?[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add(f"UU_ITE_32_{m.group(1) or '1'}")
    if re.search(r"Pasal\s+33\b[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add("UU_ITE_33")
    if re.search(r"Pasal\s+34\b[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add("UU_ITE_34_1")
    if re.search(r"Pasal\s+35\b[^.\n]{0,120}(?:ITE|Informasi dan Transaksi)", text, re.I):
        found.add("UU_ITE_35")

    for m in re.finditer(r"Pasal\s+65\s*(?:ayat\s*\(?\s*([123])\s*\)?)?[^.\n]{0,120}(?:PDP|Pelindungan Data Pribadi|Perlindungan Data Pribadi)", text, re.I):
        found.add(f"UU_PDP_65_{m.group(1) or '2'}")
    for m in re.finditer(r"Pasal\s+67\s*(?:ayat\s*\(?\s*([123])\s*\)?)?[^.\n]{0,120}(?:PDP|Pelindungan Data Pribadi|Perlindungan Data Pribadi)", text, re.I):
        found.add(f"UU_PDP_67_{m.group(1) or '2'}")

    for num in ["263", "282", "303", "310", "311", "315", "335", "362", "363", "368", "369", "372", "378", "379", "406", "480"]:
        if re.search(rf"Pasal\s+{num}\b[^.\n]{{0,80}}KUHP", text, re.I):
            found.add(f"KUHP_{num}")

    return sorted(p for p in found if p in valid_ids)


def build_clean_query(teks: str) -> str:
    """Menyusun ringkasan kronologi 2-3 kalimat tanpa menyebut nomor pasal atau ancaman pidana."""
    cleaned = re.sub(r"^[A-Za-z\s,.-]{2,35}\(ANTARA\)\s*[-–—]\s*", "", teks.strip())
    sents = re.split(r"(?<=[.!?])\s+", cleaned.replace("\n", " "))
    bad_pat = re.compile(
        r"\b(Pasal|KUHP|UU\s+ITE|UU\s+PDP|UU\s+Nomor|Undang-Undang|dijerat|disangkakan|didakwa|"
        r"ancaman\s+hukuman|pidana\s+penjara|denda\s+paling|Baca\s+juga|Pewarta|Editor|Copyright|"
        r"Dilarang\s+keras|konferensi\s+pers|saat\s+dikonfirmasi)\b",
        re.I,
    )
    good = []
    for s in sents:
        s = s.strip()
        if len(s) < 35 or bad_pat.search(s):
            continue
        good.append(s)
        if len(" ".join(good)) >= 260 or len(good) >= 3:
            break
    return " ".join(good).strip()


def ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return set(zip(*(toks[i:] for i in range(n)))) if len(toks) >= n else set()


def antara_id(url: str) -> str | None:
    """Mengambil ID numerik artikel AntaraNews dari URL."""
    m = re.search(r"antaranews\.com/berita/(\d+)", url or "")
    return m.group(1) if m else None


def jaccard(a: set, b: set) -> float:
    return (len(a & b) / len(a | b)) if a and b else 0.0


def main():
    parser = argparse.ArgumentParser(description="Scrape berita perkara hukum AntaraNews ke dataset_finetune.jsonl")
    parser.add_argument("--pages", type=int, default=2, help="Jumlah halaman pencarian per kueri")
    parser.add_argument("--dry-run", action="store_true", help="Hanya tampilkan ringkasan tanpa menulis ke dataset")
    args = parser.parse_args()

    ft = [json.loads(l) for l in open(DATASET_PATH, encoding="utf-8") if l.strip()]
    test = json.load(open(CASES_PATH, encoding="utf-8"))
    corpus = json.load(open(CORPUS_PATH, encoding="utf-8"))
    valid_ids = {c["id_pasal"] for c in corpus}

    existing_urls = {r.get("sumber", "") for r in ft if r.get("sumber")}
    existing_antara_ids = {aid for u in existing_urls if (aid := antara_id(u))}
    test_antara_ids = {aid for c in test if (aid := antara_id(c.get("sumber_referensi", "")))}
    test_ng = [ngrams(c["kronologi"]) for c in test]
    ft_ng = [ngrams(r["query"]) for r in ft]
    ft_4ng = [(r["perkara_id"], ngrams((r.get("teks_asli") or "")[:1500] + " " + r["query"], n=4)) for r in ft if r["jenis"] == "berita"]

    case_action_pat = re.compile(r"\b(tersangka|terdakwa|ditangkap|diamankan|ditahan|ditetapkan|divonis|pelaku)\b", re.I)
    charge_pat = re.compile(r"\b(dijerat|disangkakan|didakwa|dikenakan|terancam|melanggar)\b", re.I)
    roundup_pat = re.compile(
        r"(kriminal[- ]kemarin|kriminal[- ]sepekan|\bsepekan\b|\bterpopuler\b|\bkilas\b|\brangkuman\b|sejumlah\s+peristiwa|berita\s+pilihan)",
        re.I,
    )
    non_krono_pat = re.compile(
        r"\b(imbauan|literasi|pentingnya|jangan\s+coba|respons|tanggapi|minta\s+polisi|"
        r"apresiasi|harap\s+polisi|keberatan|pakar|pengamat|akademisi|kuasa\s+hukum|"
        r"anggota\s+dpr|komisi\s+[i1-9]+|kompolnas|kpu\s+harus|rekomendasikan|"
        r"bisa\s+diselesaikan\s+lewat\s+ptun|masih\s+berstatus\s+anggota)\b",
        re.I,
    )
    test_perkara_pat = re.compile(
        r"\b(brigadir\s*j|ferdy\s*sambo|putri\s*candrawathi|agus\s*nurpatria|chuck\s*putranto|"
        r"arif\s*rachman|hendra\s*kurniawan|baiquni\s*wibowo|irfan\s*widyanto|"
        r"rekening\s*dormant|204\s*miliar|hotel\s*aruss|1xbet|kamboja\s*dan\s*china|"
        r"pengendali\s*situs\s*judol\s*di\s*jakbar|indra\s*kenz|doni\s*salmanan|"
        r"love\s*scam(?:m)?ing?\s*jaringan\s*internasional)\b",
        re.I,
    )

    seen_urls = set(existing_urls)
    candidate_urls = []
    for q in DEFAULT_QUERIES:
        links = get_search_links(q, max_pages=args.pages)
        for u in links:
            aid = antara_id(u)
            if u in seen_urls or (aid and (aid in existing_antara_ids or aid in test_antara_ids)):
                continue
            if roundup_pat.search(u):
                continue
            seen_urls.add(u)
            if aid:
                existing_antara_ids.add(aid)
            candidate_urls.append(u)

    print(f"Tautan baru ditemukan: {len(candidate_urls)}")

    max_r = max((int(r["case_id"].split("_R")[1]) for r in ft if r["case_id"].startswith("TRN_R")), default=0)
    max_p = max((int(r["perkara_id"].split("_R")[1]) for r in ft if r["perkara_id"].startswith("PRK_R")), default=0)

    new_rows = []
    rejected = Counter()
    for url in candidate_urls:
        art = extract_article(url)
        if not art:
            rejected["fetch_or_short"] += 1
            continue
        slug = url.split("/")[-1].replace("-", " ") if "/" in url else ""
        if roundup_pat.search(url) or roundup_pat.search(art["title"]) or roundup_pat.search(art["teks_asli"][:400]):
            rejected["roundup"] += 1
            continue
        txt = art["teks_asli"]
        if test_perkara_pat.search(txt + " " + slug):
            rejected["same_perkara_as_test"] += 1
            continue
        if not (case_action_pat.search(txt) and charge_pat.search(txt)):
            rejected["not_criminal_case"] += 1
            continue
        pasals = extract_pasals_strict(txt, valid_ids)
        if not pasals:
            rejected["no_strict_pasal"] += 1
            continue
        query = build_clean_query(txt)
        if len(query) < 100 or non_krono_pat.search(slug) or non_krono_pat.search(query):
            rejected["non_kronologi_or_short"] += 1
            continue
        q_ng = ngrams(query)
        t_ng = ngrams(txt[:800])
        if any(jaccard(q_ng, ng) > 0.18 or jaccard(t_ng, ng) > 0.18 for ng in test_ng):
            rejected["test_leak"] += 1
            continue
        if any(jaccard(q_ng, ng) > 0.35 for ng in ft_ng):
            rejected["ft_dup"] += 1
            continue
        ft_ng.append(q_ng)

        # Beri perkara_id yang sama jika 4-gram teks mirip dengan perkara yang sudah ada
        art_4ng = ngrams(txt[:1500] + " " + query, n=4)
        matched_pid = None
        for pid_existing, ng_existing in ft_4ng:
            if jaccard(art_4ng, ng_existing) >= 0.10:
                matched_pid = pid_existing
                break
        if matched_pid is None:
            max_p += 1
            matched_pid = f"PRK_R{max_p:03d}"
        ft_4ng.append((matched_pid, art_4ng))

        idx = len(new_rows) + 1
        new_rows.append({
            "case_id": f"TRN_R{max_r + idx:03d}",
            "perkara_id": matched_pid,
            "query": query,
            "id_pasal": pasals,
            "sumber": url,
            "jenis": "berita",
            "teks_asli": txt,
        })
        time.sleep(0.2)

    print(f"Lolos filter: {len(new_rows)} | Ditolak: {dict(rejected)}")
    if not args.dry_run and new_rows:
        all_rows = ft + new_rows
        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Disimpan ke {DATASET_PATH} (total {len(all_rows)} baris)")


if __name__ == "__main__":
    main()
