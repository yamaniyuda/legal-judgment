"""Konfigurasi terpusat untuk path data, model, dan hyperparameter eksperimen."""

from pathlib import Path

# Direktori root proyek
ROOT_DIR = Path(__file__).resolve().parent.parent

# Path data, model lokal, artefak indeks, dan hasil evaluasi
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DENSE_MODELS_DIR = MODELS_DIR / "dense"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"
CORPUS_PATH = DATA_DIR / "pasal_corpus.json"
CASES_PATH = DATA_DIR / "test_cases.json"
SUMMARY_CSV_PATH = RESULTS_DIR / "hasil_evaluasi_retrieval.csv"
ERROR_CSV_PATH = RESULTS_DIR / "error_analysis_hybrid.csv"

# Konfigurasi model embedding (disimpan lokal di folder models/dense/ agar mandiri)
E5_MODEL_NAME = "intfloat/multilingual-e5-base"
E5_LOCAL_DIR = DENSE_MODELS_DIR / "multilingual-e5-base"

# Hyperparameter retrieval & fusion
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
