"""Utilitas pemuatan data dan pembentukan skema representasi pasal."""

import json
import re
from pathlib import Path
from typing import List, Tuple

from src.config import CASES_PATH, CORPUS_PATH


def load_data(
    corpus_path: Path = CORPUS_PATH,
    cases_path: Path = CASES_PATH,
) -> Tuple[List[dict], List[dict]]:
    """Memuat korpus pasal dan dataset kasus uji dari file JSON."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    return corpus, cases


def classify_pasal_cluster(item: dict) -> str:
    """Mengelompokkan pasal ke dalam klaster hukum fungsional.

    Klaster ini membantu membedakan pasal delik substantif (yang langsung
    dilanggar pelaku) dari pasal sanksi pidana (Pasal 45-52 UU ITE,
    Pasal 67-73 UU PDP) maupun ketentuan umum/administratif/prosedural.
    """
    pid = item["id_pasal"]
    if pid.startswith("KUHP_"):
        return "delik_substantif"

    if pid.startswith("UU_PDP_"):
        m = re.match(r"UU_PDP_(\d+)", pid)
        if not m:
            return "ketentuan_umum"
        num = int(m.group(1))
        if num in (65, 66):
            return "delik_substantif"
        if 67 <= num <= 73:
            return "sanksi_pidana"
        return "ketentuan_umum"

    if not pid.startswith("UU_ITE_"):
        return "ketentuan_umum"

    # Ekstrak nomor pasal utama (mis. '27A' dari 'UU_ITE_27A' atau '30' dari 'UU_ITE_30_1')
    m = re.match(r"UU_ITE_(\d+)", pid)
    if not m:
        return "ketentuan_umum"
    num = int(m.group(1))

    if 27 <= num <= 37:
        return "delik_substantif"
    if 45 <= num <= 52:
        return "sanksi_pidana"
    return "ketentuan_umum"


def build_passages(corpus: List[dict], schema_mode: str) -> List[str]:
    """Membangun teks representasi pasal berdasarkan skema yang dipilih.

    Skema yang didukung:
      - 'pasal_only'       : hanya bunyi pasal normatif.
      - 'with_penjelasan'  : kategori + nomor pasal + bunyi pasal + penjelasan.
      - 'structured_delik' : representasi terstruktur dengan klaster hukum & konteks.
    """
    if schema_mode == "pasal_only":
        return [item["bunyi_pasal"] for item in corpus]

    if schema_mode == "with_penjelasan":
        return [
            f"Kategori: {item.get('kategori', '')}. "
            f"Pasal: {item.get('nomor_pasal', '')} {item.get('ayat', '')}. "
            f"Bunyi: {item['bunyi_pasal']} "
            f"Penjelasan: {item.get('penjelasan_pasal', '')}"
            for item in corpus
        ]

    if schema_mode == "structured_delik":
        passages = []
        for item in corpus:
            cluster = classify_pasal_cluster(item)
            cluster_label = {
                "delik_substantif": "Tindak Pidana / Perbuatan yang Dilarang",
                "sanksi_pidana": "Ketentuan Ancaman Sanksi Pidana",
                "ketentuan_umum": "Ketentuan Umum, Transaksi, dan Prosedural",
            }[cluster]
            passages.append(
                f"Jenis Norma: {cluster_label}. "
                f"Topik Hukum: {item.get('kategori', '')}. "
                f"Undang-Undang: {item.get('nama_uu', '')} {item.get('nomor_pasal', '')} {item.get('ayat', '')}. "
                f"Rumusan Pasal: {item['bunyi_pasal']} "
                f"Konteks & Penjelasan: {item.get('penjelasan_pasal', '')}"
            )
        return passages

    raise ValueError(f"Schema mode tidak dikenal: {schema_mode}")
