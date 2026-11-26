"""Tests de la base vectorielle avec de petits vecteurs « jouets » (pas de modèle)."""

import numpy as np
import pytest

from rag.chunking import Chunk
from rag.vectorstore import build_index, get_client, search_by_vector


def make_chunk(i: int, doc_id: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_p1_c{i}", doc_id=doc_id, title=f"Titre {doc_id}",
        url="https://exemple.fr", page=1, position=i, text=f"texte {i}",
    )


# 3 vecteurs orthogonaux : chacun pointe dans une direction différente.
CHUNKS = [make_chunk(0, "doc_a"), make_chunk(1, "doc_a"), make_chunk(2, "doc_b")]
VECTORS = np.eye(3, dtype=np.float32)


@pytest.fixture
def collection(tmp_path):
    return build_index(CHUNKS, VECTORS, client=get_client(tmp_path), name="test_collection")


def test_index_contains_all_chunks(collection):
    assert collection.count() == 3


def test_nearest_neighbour_comes_first_with_metadata(collection):
    results = search_by_vector(np.array([0.1, 0.9, 0.0]), k=2, collection=collection)
    assert results[0].chunk_id == "doc_a_p1_c1"
    assert results[0].title == "Titre doc_a" and results[0].page == 1
    assert results[0].score > results[1].score


def test_identical_vector_has_score_one(collection):
    results = search_by_vector(np.array([0.0, 0.0, 1.0]), k=1, collection=collection)
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_metadata_filter(collection):
    results = search_by_vector(np.array([1.0, 0.0, 0.0]), k=3, collection=collection, where={"doc_id": "doc_b"})
    assert [r.chunk_id for r in results] == ["doc_b_p1_c2"]


def test_rebuild_does_not_duplicate(tmp_path):
    client = get_client(tmp_path)
    build_index(CHUNKS, VECTORS, client=client, name="test_collection")
    assert build_index(CHUNKS, VECTORS, client=client, name="test_collection").count() == 3


def test_mismatched_lengths_raise(tmp_path):
    with pytest.raises(ValueError):
        build_index(CHUNKS, VECTORS[:2], client=get_client(tmp_path), name="test_collection")
