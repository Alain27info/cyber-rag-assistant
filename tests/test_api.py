"""Tests de l'API : on remplace le pipeline RAG par de fausses fonctions.

On teste ainsi le contrat de l'API (routes, validation, format JSON) en
quelques millisecondes, sans charger les modèles.
"""

import os

os.environ["CYBERRAG_SKIP_WARMUP"] = "1"

import pytest
from fastapi.testclient import TestClient

import api.main as api
from rag.generation import NO_ANSWER, Answer
from rag.vectorstore import SearchResult

PASSAGE = SearchResult(
    chunk_id="cm_hameconnage_p1_c0", text="Changez   immédiatement\nvotre mot de passe.",
    title="Fiche réflexe - L'hameçonnage", url="https://exemple.fr/hameconnage.pdf", page=1, score=0.9,
)


@pytest.fixture
def client(monkeypatch):
    def fake_answer(question, k):
        if "Cisco" in question:
            return Answer(question, NO_ANSWER, [], 0.01, 0.0, 0.83, refused=True)
        return Answer(question, "Changez votre mot de passe. [1]", [PASSAGE], 0.05, 1.5, 0.88)

    monkeypatch.setattr(api, "run_answer", fake_answer)
    monkeypatch.setattr(api, "run_search", lambda question, k: [PASSAGE] * min(k, 2))
    with TestClient(api.app) as c:
        yield c


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": False}


def test_ask_returns_answer_with_numbered_sources(client):
    r = client.post("/ask", json={"question": "J'ai cliqué sur un lien d'hameçonnage"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Changez votre mot de passe. [1]"
    assert body["refused"] is False
    assert body["sources"][0] == {
        "number": 1, "title": "Fiche réflexe - L'hameçonnage", "page": 1,
        "url": "https://exemple.fr/hameconnage.pdf", "excerpt": "Changez immédiatement votre mot de passe.",
    }


def test_ask_out_of_scope_is_refused(client):
    body = client.post("/ask", json={"question": "Configurer un routeur Cisco"}).json()
    assert body["refused"] is True and body["answer"] == NO_ANSWER and body["sources"] == []


def test_search_respects_k(client):
    body = client.post("/search", json={"question": "mot de passe", "k": 1}).json()
    assert len(body["sources"]) == 1


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": "ab"}, {"question": "x" * 501}, {"question": "question valide", "k": 0}, {"question": "question valide", "k": 11}],
)
def test_invalid_requests_are_rejected_with_422(client, payload):
    assert client.post("/ask", json=payload).status_code == 422
