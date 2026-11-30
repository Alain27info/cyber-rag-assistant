"""Configuration centralisée du projet (chemins, modèles, hyperparamètres)."""

import os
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
TOP_K = int(os.getenv("CYBERRAG_TOP_K", "3"))  # segments récupérés par question (3 : voir README, Évaluation)
RETRIEVAL_METHOD = "dense"  # "dense", "bm25" ou "hybrid" (voir eval/evaluate_retrieval.py)

# Modèle d'embeddings multilingue (gère bien le français)
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# LLM de génération (local). Deux moteurs interchangeables :
#   "ollama"       : llama.cpp via Ollama, modèle quantifié 4 bits (rapide sur CPU)
#   "transformers" : Hugging Face Transformers + PyTorch, bfloat16
LLM_BACKEND = os.getenv("CYBERRAG_LLM_BACKEND", "ollama")
OLLAMA_MODEL = os.getenv("CYBERRAG_OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # modèle du moteur "transformers"
LLM_MAX_NEW_TOKENS = int(os.getenv("CYBERRAG_MAX_TOKENS", "200"))  # longueur max. de la réponse
ANSWER_MAX_POINTS = int(os.getenv("CYBERRAG_MAX_POINTS", "4"))     # nombre max. de points demandés
# L'écriture représente ~60 % du temps de réponse : des réponses plus courtes sont
# le levier de vitesse le plus efficace (voir scripts/benchmark_llm.py).

# Garde-fou : en dessous de ce score cosinus pour le meilleur passage, la question
# est jugée hors du corpus et le LLM n'est pas appelé. Calibré sur 30 questions du
# corpus (score min 0,848) et 8 questions hors corpus (score max 0,841).
RELEVANCE_THRESHOLD = 0.845
