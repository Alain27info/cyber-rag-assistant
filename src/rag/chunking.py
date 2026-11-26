"""Étape 2 — Découpage des pages en segments (chunking).

Pourquoi découper ?
    1. Précision de la recherche : un segment court parle d'UN sujet. Son
       vecteur (étape 3) représente bien ce sujet, alors que le vecteur d'une
       page entière est une « moyenne » floue de plusieurs sujets.
    2. Taille du prompt : à l'étape 6, on donnera au LLM les meilleurs segments.
       Des segments courts permettent d'en envoyer plusieurs sans dépasser sa
       fenêtre de contexte, et sans le noyer sous du texte inutile.
    3. Limite du modèle d'embeddings : il ne lit qu'un nombre limité de tokens
       (512 pour E5) et ignore la suite.

Comment ?
    Avec `RecursiveCharacterTextSplitter` de LangChain. Il essaie de couper aux
    frontières les plus « naturelles » d'abord (paragraphe, puis ligne, puis
    phrase, puis mot) et ne descend au niveau inférieur que si le morceau reste
    trop long. On évite ainsi de couper au milieu d'une phrase.

    Un chevauchement (overlap) répète la fin d'un segment au début du suivant :
    une idée à cheval sur une frontière reste lisible en entier dans au moins
    un des deux segments.

Usage :
    python -m rag.chunking      # data/processed/pages.jsonl -> chunks.jsonl
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, PROCESSED_DIR
from rag.ingestion import Page, read_pages

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"

# Frontières essayées dans l'ordre, de la plus forte à la plus faible.
SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


@dataclass
class Chunk:
    """Un segment de texte : l'unité qui sera vectorisée puis recherchée."""

    chunk_id: str  # identifiant unique et stable, ex. « cm_hameconnage_p1_c0 »
    doc_id: str
    title: str
    url: str
    page: int      # page d'origine -> permet de citer la source précisément
    position: int  # rang du segment dans la page
    text: str


def make_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",  # le point reste à la fin de sa phrase
        strip_whitespace=True,
    )


def chunk_pages(
    pages: list[Page], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Découpe chaque page en segments, en recopiant ses métadonnées.

    On découpe page par page (et non le document entier) : un segment
    appartient ainsi toujours à une seule page, que l'on peut citer.
    """
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(splitter.split_text(page.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}_p{page.page}_c{i}",
                    doc_id=page.doc_id,
                    title=page.title,
                    url=page.url,
                    page=page.page,
                    position=i,
                    text=text,
                )
            )
    return chunks


def save_chunks(chunks: list[Chunk], path: Path = CHUNKS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_chunks(path: Path = CHUNKS_FILE) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def describe(chunks: list[Chunk]) -> str:
    """Statistiques de taille des segments (en caractères)."""
    sizes = sorted(len(c.text) for c in chunks)
    n = len(sizes)
    return (
        f"{n} segments | taille min {sizes[0]}, médiane {sizes[n // 2]}, "
        f"max {sizes[-1]}, moyenne {sum(sizes) // n} caractères"
    )


def main() -> None:
    chunks = chunk_pages(read_pages())
    save_chunks(chunks)
    print(f"CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}")
    print(describe(chunks))
    print(f"→ {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
