"""Tests de la construction du prompt (sans charger le LLM)."""

from rag.generation import NO_ANSWER, SYSTEM_PROMPT, build_messages, format_context
from rag.vectorstore import SearchResult


def passage(title: str, page: int, text: str) -> SearchResult:
    return SearchResult(chunk_id="x", text=text, title=title, url="https://exemple.fr", page=page, score=1.0)


PASSAGES = [
    passage("Fiche - Hameçonnage", 1, "Ne cliquez pas\nsur les liens."),
    passage("Fiche - Mots de passe", 2, "Utilisez 12 caractères."),
]


def test_context_numbers_passages_with_title_and_page():
    context = format_context(PASSAGES)
    assert context.startswith("[1] Fiche - Hameçonnage (page 1)\nNe cliquez pas sur les liens.")
    assert "[2] Fiche - Mots de passe (page 2)\nUtilisez 12 caractères." in context


def test_messages_have_system_rules_then_sources_and_question():
    messages = build_messages("Que faire ?", PASSAGES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    user = messages[1]["content"]
    assert user.index("Sources") < user.index("[1]") < user.index("Question : Que faire ?")


def test_system_prompt_contains_grounding_rules():
    assert "UNIQUEMENT" in SYSTEM_PROMPT and "[1]" in SYSTEM_PROMPT
    assert NO_ANSWER in SYSTEM_PROMPT
