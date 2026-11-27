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

# LLM de génération (local, Hugging Face Transformers)
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_MAX_NEW_TOKENS = 300  # longueur maximale de la réponse (≈ 200 mots)

# Garde-fou : en dessous de ce score cosinus pour le meilleur passage, la question
# est jugée hors du corpus et le LLM n'est pas appelé. Calibré sur 30 questions du
# corpus (score min 0,848) et 8 questions hors corpus (score max 0,841).
RELEVANCE_THRESHOLD = 0.845
