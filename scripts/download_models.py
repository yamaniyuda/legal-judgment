"""Skrip Python untuk mengunduh dan menyimpan model HuggingFace langsung ke folder codebase."""

import argparse
import os
import sys
from pathlib import Path

# Nonaktifkan hf-xet agar pengunduhan melalui HTTPS standar lebih stabil
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentence_transformers import SentenceTransformer

from src.config import E5_LOCAL_DIR, E5_MODEL_NAME, MODELS_DIR


def download_hf_model(repo_id: str, target_dir: Path) -> Path:
    """Mengunduh model SentenceTransformer dari HuggingFace dan menyimpannya ke folder proyek."""
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Memuat & menyimpan model '{repo_id}' ke: {target_dir} ...")
    try:
        # Gunakan cache lokal terlebih dahulu jika sudah tersedia
        model = SentenceTransformer(repo_id, local_files_only=True)
    except Exception:
        model = SentenceTransformer(repo_id)
    model.save(str(target_dir))
    print(f"Selesai! Model tersimpan di {target_dir}")
    return target_dir


def main():
    parser = argparse.ArgumentParser(description="Unduh model HuggingFace ke folder models/ proyek.")
    parser.add_argument(
        "--repo",
        default=E5_MODEL_NAME,
        help=f"ID repositori HuggingFace (default: {E5_MODEL_NAME})",
    )
    parser.add_argument(
        "--out",
        default=str(E5_LOCAL_DIR),
        help=f"Folder tujuan di dalam codebase (default: {E5_LOCAL_DIR})",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_hf_model(args.repo, Path(args.out))


if __name__ == "__main__":
    main()
