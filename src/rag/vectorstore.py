"""Étape 4 — Indexation des vecteurs dans une base vectorielle (ChromaDB).

Pourquoi une base vectorielle ?
    À l'étape 3, la recherche comparait la question à TOUS les vecteurs, un par
    un (recherche exhaustive). C'est instantané pour 130 segments, mais le coût
    grandit avec le corpus : 10 millions de segments = 10 millions de calculs
    par question.

    Une base vectorielle construit un INDEX, une structure qui permet de trouver
    les plus proches voisins sans tout parcourir. ChromaDB utilise HNSW
    (Hierarchical Navigable Small World) : un graphe où chaque vecteur est relié
    à quelques voisins proches, organisé en niveaux comme un réseau routier
    (autoroutes -> routes -> rues). La recherche saute de proche en proche vers
    la zone de la question au lieu de tout visiter.

    Le prix à payer : HNSW est une recherche APPROXIMATIVE (ANN, Approximate
    Nearest Neighbors). Elle trouve presque toujours les vrais plus proches
    voisins, mais sans garantie absolue.

    La base apporte aussi :
      - la persistance : l'index est sauvegardé sur disque (data/index/) ;
      - les métadonnées stockées avec chaque vecteur (titre, page, URL) ;
      - le filtrage : chercher uniquement dans un document donné.

Usage :
    python -m rag.vectorstore   # construit l'index à partir des embeddings
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np

from rag.chunking import Chunk, read_chunks
from rag.config import INDEX_DIR, TOP_K

COLLECTION_NAME = "cybermalveillance"


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    title: str
    url: str
    page: int
    score: float  # similarité cosinus (1 = identique)


def get_client(path: Path = INDEX_DIR) -> chromadb.ClientAPI:
    """Client ChromaDB persistant : les données sont stockées dans `path`."""
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=chromadb.Settings(anonymized_telemetry=False))


def build_index(
    chunks: list[Chunk],
    vectors: np.ndarray,
    client: chromadb.ClientAPI | None = None,
    name: str = COLLECTION_NAME,
    batch_size: int = 500,
) -> chromadb.Collection:
    """(Re)construit la collection à partir des segments et de leurs vecteurs.

    - On supprime l'ancienne collection : reconstruire donne toujours le même
      résultat (opération idempotente), sans doublons.
    - `embedding_function=None` : on fournit nos propres vecteurs (calculés avec
      E5 à l'étape 3). Chroma n'utilise donc pas son modèle par défaut.
    - `space: cosine` : distance = 1 - similarité cosinus.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} segments mais {len(vectors)} vecteurs")
    client = client or get_client()
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(
        name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c.chunk_id for c in batch],
            embeddings=vectors[start : start + batch_size],
            documents=[c.text for c in batch],
            metadatas=[
                {"doc_id": c.doc_id, "title": c.title, "url": c.url, "page": c.page, "position": c.position}
                for c in batch
            ],
        )
    return collection


def get_collection(client: chromadb.ClientAPI | None = None, name: str = COLLECTION_NAME) -> chromadb.Collection:
    return (client or get_client()).get_collection(name, embedding_function=None)


def search_by_vector(
    query_vector: np.ndarray,
    k: int = TOP_K,
    collection: chromadb.Collection | None = None,
    where: dict | None = None,
) -> list[SearchResult]:
    """Renvoie les k segments les plus proches d'un vecteur, du plus au moins proche.

    `where` filtre sur les métadonnées, ex. {"doc_id": "cm_mots_de_passe"}.
    """
    collection = collection or get_collection()
    res = collection.query(
        query_embeddings=[np.asarray(query_vector, dtype=np.float32)],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        SearchResult(
            chunk_id=cid,
            text=doc,
            title=meta["title"],
            url=meta["url"],
            page=int(meta["page"]),
            score=1.0 - dist,
        )
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def search(question: str, k: int = TOP_K, where: dict | None = None) -> list[SearchResult]:
    """Recherche sémantique à partir d'une question en langage naturel."""
    from rag.embeddings import embed_query  # import tardif : charge le modèle seulement si besoin

    return search_by_vector(embed_query(question), k=k, where=where)


def main() -> None:
    import time

    from rag.embeddings import load_embeddings

    chunks = read_chunks()
    ids, vectors = load_embeddings()
    if [c.chunk_id for c in chunks] != ids:
        raise SystemExit("Embeddings obsolètes : relancez `python -m rag.embeddings`.")
    start = time.perf_counter()
    collection = build_index(chunks, vectors)
    print(f"Index construit en {time.perf_counter() - start:.2f} s : {collection.count()} vecteurs")
    print(f"→ {INDEX_DIR}")


if __name__ == "__main__":
    main()
