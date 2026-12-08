"""Implementasi sparse retriever berbasis Okapi BM25 untuk teks hukum Indonesia."""

import math
import re
from collections import Counter
from typing import Dict, List

from src.config import BM25_B, BM25_K1
from src.models.base import BaseRetriever

# Stopword umum dan kata pembuka standar pasal UU di Indonesia
INDONESIAN_LEGAL_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau",
    "dalam", "secara", "oleh", "sebagai", "tersebut", "itu", "ini", "adalah",
    "setiap", "orang", "barang", "siapa", "suatu", "melalui", "karena", "agar",
    "serta", "atas", "bagi", "bahwa", "dapat", "akan", "telah",
}


def tokenize_legal_id(text: str) -> List[str]:
    """Menormalisasi huruf kecil, menghapus tanda baca, dan membuang stopword."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [
        tok for tok in text.split()
        if len(tok) > 2 and tok not in INDONESIAN_LEGAL_STOPWORDS
    ]


class BM25Retriever(BaseRetriever):
    """Retriever leksikal berbasis Okapi BM25."""

    def __init__(self, documents: List[str], k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [tokenize_legal_id(doc) for doc in documents]
        self.n_docs = len(self.tokenized_docs)
        self.avgdl = sum(len(d) for d in self.tokenized_docs) / max(self.n_docs, 1)

        # Hitung document frequency (DF) untuk setiap term unik
        self.df: Counter = Counter()
        for doc in self.tokenized_docs:
            for term in set(doc):
                self.df[term] += 1

        # Hitung Inverse Document Frequency (IDF) menggunakan formula Okapi BM25
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }

    def get_scores(self, query: str) -> List[float]:
        """Menghitung skor BM25 untuk seluruh dokumen terhadap query."""
        q_terms = tokenize_legal_id(query)
        scores: List[float] = []

        for doc in self.tokenized_docs:
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_terms:
                if term in tf:
                    freq = tf[term]
                    denom = freq + self.k1 * (
                        1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9))
                    )
                    score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)

        return scores

    def rank(self, query: str) -> List[int]:
        """Mengurutkan indeks dokumen berdasarkan skor BM25 tertinggi."""
        scores = self.get_scores(query)
        return sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
