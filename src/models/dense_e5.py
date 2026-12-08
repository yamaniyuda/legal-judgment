"""Implementasi dense retriever berbasis intfloat/multilingual-e5-base."""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.models.base import BaseRetriever


class DenseE5Retriever(BaseRetriever):
    """Retriever semantik menggunakan keluarga model E5 dengan prefix 'query:' / 'passage:'."""

    def __init__(self, model: SentenceTransformer, passages: List[str]):
        self.model = model
        # Prefix 'passage: ' wajib untuk model E5 agar ruang embedding selaras
        prefixed_passages = [f"passage: {p}" for p in passages]
        self.doc_embeddings = self.model.encode(
            prefixed_passages,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def get_scores(self, query: str) -> np.ndarray:
        """Menghitung cosine similarity (dot product L2-normalized) terhadap semua pasal."""
        q_emb = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.dot(self.doc_embeddings, q_emb)

    def rank(self, query: str) -> List[int]:
        """Mengurutkan indeks pasal berdasarkan kemiripan semantik tertinggi."""
        sims = self.get_scores(query)
        return list(np.argsort(-sims))
