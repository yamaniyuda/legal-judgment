"""Implementasi sparse/subword retriever berbasis TF-IDF (Word + Char N-gram)."""

from typing import List

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.models.base import BaseRetriever
from src.models.bm25_retriever import INDONESIAN_LEGAL_STOPWORDS


class TFIDFRetriever(BaseRetriever):
    """Retriever gabungan TF-IDF word n-gram (1-2) dan character n-gram (3-5).

    Kombinasi word dan char_wb n-gram sangat efektif menangani variasi
    morfologi imbuhan bahasa Indonesia (mis. meretas/peretasan, memalsukan/pemalsuan).
    """

    def __init__(self, passages: List[str]):
        self.word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=list(INDONESIAN_LEGAL_STOPWORDS),
        )
        self.char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )

        # Gabungkan matriks fitur word dan char n-gram menjadi satu representasi sparse
        w_mat = self.word_vec.fit_transform(passages)
        c_mat = self.char_vec.fit_transform(passages)
        self.doc_matrix = hstack([w_mat * 1.2, c_mat * 0.8]).tocsr()

    def get_scores(self, query: str) -> np.ndarray:
        """Menghitung cosine similarity antara query dan seluruh pasal."""
        qw = self.word_vec.transform([query])
        qc = self.char_vec.transform([query])
        q_mat = hstack([qw * 1.2, qc * 0.8]).tocsr()
        return cosine_similarity(q_mat, self.doc_matrix).ravel()

    def rank(self, query: str) -> List[int]:
        """Mengurutkan indeks pasal berdasarkan skor TF-IDF tertinggi."""
        scores = self.get_scores(query)
        return list(np.argsort(-scores))
