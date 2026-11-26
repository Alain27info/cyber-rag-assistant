"""Configuration centralisée du projet (chemins, modèles, hyperparamètres)."""

from pathlib import Path

# --- Chemins ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # PDF sources
PROCESSED_DIR = DATA_DIR / "processed"  # textes extraits, segments
INDEX_DIR = DATA_DIR / "index"          # base vectorielle persistée
SOURCES_FILE = DATA_DIR / "sources.csv" # liste des documents du corpus

# --- Hyperparamètres (ajustés aux étapes suivantes) ------------------------
CHUNK_SIZE = 800        # nombre de caractères par segment
CHUNK_OVERLAP = 150     # chevauchement entre segments consécutifs
TOP_K = 4               # nombre de segments récupérés par question
RETRIEVAL_METHOD = "dense"  # "dense", "bm25" ou "hybrid" (voir eval/evaluate_retrieval.py)

# Modèle d'embeddings multilingue (gère bien le français)
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
