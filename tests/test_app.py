"""Tests de l'interface Streamlit, sans API réelle.

AppTest exécute le script Streamlit « sans navigateur » et permet d'inspecter
ce qui serait affiché, puis de simuler des actions (saisie, clic).
"""

import sys
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))
import api_client  # noqa: E402

SOURCE = {"number": 1, "title": "Fiche réflexe - L'hameçonnage", "page": 1, "url": "https://exemple.fr/f.pdf", "excerpt": "Changez votre mot de passe"}


def test_source_link_points_to_pdf_page():
    assert api_client.source_link(SOURCE) == "https://exemple.fr/f.pdf#page=1"


def test_unreachable_api_raises_readable_error(monkeypatch):
    monkeypatch.setattr(api_client, "API_URL", "http://127.0.0.1:9")  # port fermé
    with pytest.raises(api_client.ApiError, match="injoignable"):
        api_client.ask("Que faire ?", 4)


def test_invalid_question_error_is_explained(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(422, json={"detail": [{"msg": "String should have at least 3 characters"}]})

    monkeypatch.setattr(api_client.httpx, "post", fake_post)
    with pytest.raises(api_client.ApiError, match="Question invalide"):
        api_client.search("ab", 4)


@pytest.fixture
def fake_api(monkeypatch):
    monkeypatch.setattr(api_client, "health", lambda: {"status": "ok", "models_loaded": True})
    monkeypatch.setattr(api_client, "search", lambda q, k: {"sources": [SOURCE]})

    def fake_ask(question, k):
        refused = "tarte" in question
        return {
            "answer": "Je ne trouve pas cette information." if refused else "Changez votre mot de passe. [1]",
            "refused": refused, "sources": [] if refused else [SOURCE],
            "best_score": 0.79 if refused else 0.88, "retrieval_seconds": 0.1, "generation_seconds": 0 if refused else 90,
        }

    def fake_ask_stream(question, k):
        r = fake_ask(question, k)
        yield {"type": "context", "refused": r["refused"], "best_score": r["best_score"],
               "retrieval_seconds": r["retrieval_seconds"], "sources": r["sources"]}
        for word in r["answer"].split(" "):
            yield {"type": "token", "text": word + " "}
        yield {"type": "done", "generation_seconds": r["generation_seconds"]}

    monkeypatch.setattr(api_client, "ask", fake_ask)
    monkeypatch.setattr(api_client, "ask_stream", fake_ask_stream)


def run_app() -> AppTest:
    return AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=30).run()


def test_app_shows_answer_and_sources(fake_api):
    at = run_app()
    assert at.sidebar.success[0].value == "API en ligne"
    at.chat_input[0].set_value("J'ai cliqué sur un lien suspect").run()
    assert "Changez votre mot de passe. [1]" in [m.value for m in at.markdown]
    assert any("[1] [Fiche réflexe - L'hameçonnage, page 1](https://exemple.fr/f.pdf#page=1)" in m.value for m in at.markdown)


def test_app_shows_refusal_as_info(fake_api):
    at = run_app()
    at.chat_input[0].set_value("Recette de la tarte aux pommes").run()
    assert at.info[0].value == "Je ne trouve pas cette information."


def test_app_reports_unreachable_api(monkeypatch):
    monkeypatch.setattr(api_client, "health", lambda: None)
    at = run_app()
    assert at.sidebar.error[0].value == "API injoignable"
