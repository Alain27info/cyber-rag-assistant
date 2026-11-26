"""Étape 3 — Transformer les textes en vecteurs (embeddings).

Un embedding est une liste de nombres (ici 384) qui représente le SENS d'un
texte. Le modèle a été entraîné pour que deux textes de sens proche obtiennent
des vecteurs proches, même s'ils n'ont aucun mot en commun :
« mot de passe volé » ≈ « identifiants compromis ».

On mesure la proximité de deux vecteurs avec la similarité cosinus :
    1   -> même direction (sens très proche)
    0   -> aucun rapport
Si les vecteurs sont normalisés (longueur 1), la similarité cosinus est
simplement leur produit scalaire, très rapide à calculer.

Modèle : intfloat/multilingual-e5-small
    - multilingue (le français est bien géré), 384 dimensions, 512 tokens max ;
    - petit (≈ 120 M de paramètres) : il tourne sur un processeur ordinaire.
    - E5 a été entraîné avec des préfixes : « query: » pour les questions et
      « passage: » pour les documents. Les oublier dégrade la recherche.

Usage :
    python -m rag.embeddings    # vectorise data/processed/chunks.jsonl
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import Chunk, read_chunks
from rag.config import EMBEDDING_MODEL, PROCESSED_DIR

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
EMBEDDINGS_IDS_FILE = PROCESSED_DIR / "embeddings_ids.json"


@lru_cache(maxsize=1)
def get_model(name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Charge le modèle une seule fois (il pèse plusieurs centaines de Mo)."""
    return SentenceTransformer(name, device="cpu")


def passage_text(chunk: Chunk) -> str:
    """Texte réellement vectorisé pour un segment.

    On ajoute le titre du document devant le segment (« contextual chunk
    header ») : un segment comme « CONSERVEZ LES PREUVES… » ne dit pas de
    quelle fiche il vient ; avec le titre, son vecteur porte aussi le sujet.
    """
    return f"passage: {chunk.title}\n{chunk.text}"


def embed_texts(texts: list[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
    """Vectorise des textes déjà préfixés. Renvoie une matrice (n, 384) normalisée."""
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # longueur 1 -> cosinus = produit scalaire
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return vectors.astype(np.float32)


def embed_query(question: str) -> np.ndarray:
    """Vectorise une question d'utilisateur. Renvoie un vecteur (384,)."""
    return embed_texts([f"query: {question}"])[0]


def embed_chunks(chunks: list[Chunk], show_progress: bool = False) -> np.ndarray:
    return embed_texts([passage_text(c) for c in chunks], show_progress=show_progress)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Similarité cosinus entre vecteurs normalisés (produit scalaire)."""
    return a @ b.T


def save_embeddings(chunks: list[Chunk], vectors: np.ndarray) -> None:
    EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_FILE, vectors)
    EMBEDDINGS_IDS_FILE.write_text(json.dumps([c.chunk_id for c in chunks]), encoding="utf-8")


def load_embeddings() -> tuple[list[str], np.ndarray]:
    ids = json.loads(EMBEDDINGS_IDS_FILE.read_text(encoding="utf-8"))
    return ids, np.load(EMBEDDINGS_FILE)


def main() -> None:
    import time

    chunks = read_chunks()
    start = time.perf_counter()
    vectors = embed_chunks(chunks, show_progress=True)
    elapsed = time.perf_counter() - start
    save_embeddings(chunks, vectors)
    print(f"{len(chunks)} segments vectorisés en {elapsed:.1f} s -> matrice {vectors.shape}")
    print(f"→ {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
