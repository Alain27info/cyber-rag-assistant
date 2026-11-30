"""Étape 9 — Métriques d'évaluation des réponses.

Toutes les métriques sont automatiques, déterministes et explicables : pas de
« LLM juge » (un modèle de 1,5 Md de paramètres est un mauvais juge, et un
grand modèle via API serait payant).

1. Exactitude (fact recall)  : la réponse contient-elle les faits clés attendus ?
   Chaque fait est un motif (expression régulière), ex. « 12 » caractères.
2. Erreurs connues           : la réponse contient-elle un motif interdit ?
   Ex. « 8 » pour la longueur d'un mot de passe.
3. Fidélité numérique        : tout nombre cité dans la réponse figure-t-il dans
   les sources (ou dans la question) ? Un nombre absent des sources a été
   inventé ou déformé par le LLM. Les chiffres sont les erreurs les plus
   dangereuses et les plus faciles à vérifier automatiquement.
4. Citations                 : la réponse cite-t-elle ses sources [n], et ces
   numéros existent-ils vraiment ?
5. Refus du LLM              : le LLM a-t-il répondu « je ne trouve pas » alors
   que les sources contenaient la réponse ?
"""

from __future__ import annotations

import re

# Deux formats de citation : « [1] » (prompt v2) et « (source 1) », « (sources 1 et 3) » (prompt v3).
CITATION_RE = re.compile(r"\[(\d+)\]|\(sources?\s*(\d+(?:\s*(?:,|et)\s*\d+)*)\)", re.IGNORECASE)
# « 1. », « **1.** » ou numérotation doublée « 1. 1. » en début de ligne
LIST_MARKER_RE = re.compile(r"^(?:[\s*]*\d+[.)]\**\s)+", re.MULTILINE)
NUMBER_RE = re.compile(r"\d+")


def citations(text: str) -> list[int]:
    """Numéros de sources cités : « … [1] … (sources 2 et 3) » -> [1, 2, 3]."""
    found = []
    for bracket, paren in CITATION_RE.findall(text):
        found.extend(int(n) for n in NUMBER_RE.findall(bracket or paren))
    return found


def citation_check(text: str, n_sources: int) -> tuple[bool, list[int]]:
    """(au moins une citation ?, citations invalides car hors de 1..n_sources)."""
    cited = citations(text)
    return bool(cited), sorted({n for n in cited if not 1 <= n <= n_sources})


def numbers(text: str) -> set[str]:
    """Nombres « de contenu » : sans les citations [n] ni les numéros de liste."""
    text = CITATION_RE.sub(" ", text)
    text = LIST_MARKER_RE.sub(" ", text)
    return set(NUMBER_RE.findall(text))


def unsupported_numbers(answer: str, sources: list[str], question: str = "") -> list[str]:
    """Nombres de la réponse absents des sources et de la question."""
    allowed = numbers(" ".join(sources)) | numbers(question)
    return sorted(numbers(answer) - allowed, key=int)


def fact_recall(answer: str, facts: list[str]) -> float:
    """Part des faits attendus présents dans la réponse (1.0 si aucun fait)."""
    if not facts:
        return 1.0
    return sum(bool(re.search(p, answer, re.IGNORECASE)) for p in facts) / len(facts)


def llm_refused(answer: str, no_answer: str) -> bool:
    """Le LLM lui-même a-t-il répondu « je ne trouve pas » ?

    Distinct du garde-fou (refus AVANT le LLM) : ici, le LLM avait les sources
    sous les yeux et a quand même refusé.
    """
    return no_answer.rstrip(".").lower() in answer.lower()


def forbidden_hits(answer: str, forbidden: list[str]) -> list[str]:
    """Motifs d'erreurs connues présents dans la réponse."""
    return [p for p in forbidden if re.search(p, answer, re.IGNORECASE)]
