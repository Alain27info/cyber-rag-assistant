import numpy as np
import pytest

from rag.chunking import Chunk
from rag.embeddings import cosine_similarity, embed_query, embed_texts, passage_text


def make_chunk(text: str) -> Chunk:
    return Chunk(chunk_id="c", doc_id="d", title="Fiche - Hameçonnage", url="", page=1, position=0, text=text)


def test_passage_text_has_e5_prefix_and_title():
    assert passage_text(make_chunk("Conservez les preuves.")) == "passage: Fiche - Hameçonnage\nConservez les preuves."


@pytest.fixture(scope="module")
def vectors():
    return embed_texts(
        [
            "query: Mon mot de passe a été volé.",
            "query: Mes identifiants ont été compromis.",
            "query: Quelle est la recette de la tarte aux pommes ?",
        ]
    )


def test_vectors_have_expected_shape_and_are_normalized(vectors):
    assert vectors.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_similar_meaning_scores_higher_than_unrelated(vectors):
    sims = cosine_similarity(vectors[:1], vectors[1:])[0]
    assert sims[0] > sims[1]


def test_embed_query_returns_single_vector():
    assert embed_query("Qu'est-ce qu'un rançongiciel ?").shape == (384,)
