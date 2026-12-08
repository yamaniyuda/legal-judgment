"""Utilitas training fine-tuning E5 untuk kasus multi-label tanpa false-negative dalam batch."""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class MultiLabelPairDataset(Dataset):
    """Memecah setiap kasus {query, id_pasal: [...]} menjadi pasangan (query, id_pasal).

    Setiap sampel tetap menyimpan seluruh himpunan pasal benar milik kasus tersebut
    agar pasal benar lainnya tidak dihitung sebagai negatif di dalam satu batch.
    """

    def __init__(self, jsonl_path: Path, pasal_texts: Dict[str, str]):
        self.samples: List[Tuple[str, str, str, Set[str]]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = row["case_id"]
                q_text = f"query: {row['query']}"
                pos_ids = set(row["id_pasal"])
                for pid in row["id_pasal"]:
                    if pid in pasal_texts:
                        p_text = f"passage: {pasal_texts[pid]}"
                        self.samples.append((cid, q_text, p_text, pos_ids, pid))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def masked_in_batch_infonce_loss(
    query_embs: torch.Tensor,
    passage_embs: torch.Tensor,
    batch_passage_ids: List[str],
    batch_all_positives: List[Set[str]],
    temperature: float = 0.05,
) -> torch.Tensor:
    """Menghitung InfoNCE loss dengan masking agar pasal benar lain tidak menjadi negatif.

    Args:
        query_embs: Tensor L2-normalized [B, D].
        passage_embs: Tensor L2-normalized [B, D].
        batch_passage_ids: Daftar id_pasal target pada tiap baris batch (panjang B).
        batch_all_positives: Daftar himpunan seluruh id_pasal benar untuk tiap query (panjang B).
        temperature: Skala temperatur softmax InfoNCE.
    """
    # Nonaktifkan autocast agar logits tetap float32 dan -1e9 tidak overflow fp16
    with torch.amp.autocast("cuda", enabled=False):
        # Matriks kemiripan kosinus [B, B] dalam float32
        logits = torch.matmul(query_embs.float(), passage_embs.float().T) / temperature
        batch_size = logits.size(0)

        # Masking entri (i, j) di mana j != i tetapi passage[j] juga merupakan pasal benar untuk query[i]
        false_neg_mask = torch.zeros((batch_size, batch_size), dtype=torch.bool, device=logits.device)
        for i in range(batch_size):
            pos_set_i = batch_all_positives[i]
            for j in range(batch_size):
                if i != j and batch_passage_ids[j] in pos_set_i:
                    false_neg_mask[i, j] = True

        logits = logits.masked_fill(false_neg_mask, -1e9)
        labels = torch.arange(batch_size, device=logits.device)
        return F.cross_entropy(logits, labels)
