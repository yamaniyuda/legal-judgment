"""Antarmuka dasar (abstract base class) untuk seluruh model retriever."""

from abc import ABC, abstractmethod
from typing import List


class BaseRetriever(ABC):
    """Kontrak dasar yang harus diimplementasikan setiap model retriever."""

    @abstractmethod
    def rank(self, query: str) -> List[int]:
        """Mengembalikan indeks dokumen terurut dari skor tertinggi ke terendah."""
        raise NotImplementedError
