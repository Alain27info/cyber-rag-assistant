"""Appels à l'API CyberRAG depuis l'interface (séparés pour être testables)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx

API_URL = os.getenv("CYBERRAG_API_URL", "http://localhost:8000")
ASK_TIMEOUT = 300  # une génération sur processeur peut prendre 1 à 2 minutes


class ApiError(Exception):
    """Erreur lisible par un utilisateur (API injoignable, question refusée…)."""


def _post(route: str, question: str, k: int, timeout: float) -> dict:
    try:
        r = httpx.post(f"{API_URL}{route}", json={"question": question, "k": k}, timeout=timeout)
    except httpx.ConnectError as exc:
        raise ApiError(f"L'API est injoignable à {API_URL}. Lancez-la avec : uvicorn api.main:app --port 8000") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("L'API a mis trop de temps à répondre.") from exc
    if r.status_code == 422:
        detail = r.json()["detail"][0]["msg"]
        raise ApiError(f"Question invalide : {detail}")
    if r.status_code != 200:
        raise ApiError(f"Erreur de l'API (HTTP {r.status_code}).")
    return r.json()


def health() -> dict | None:
    """État de l'API, ou None si elle est injoignable."""
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).json()
    except httpx.HTTPError:
        return None


def search(question: str, k: int) -> dict:
    return _post("/search", question, k, timeout=30)


def ask(question: str, k: int) -> dict:
    return _post("/ask", question, k, timeout=ASK_TIMEOUT)


def ask_stream(question: str, k: int) -> Iterator[dict]:
    """Réponse en streaming : événements context, token (répétés), done."""
    try:
        with httpx.stream("POST", f"{API_URL}/ask/stream", json={"question": question, "k": k}, timeout=ASK_TIMEOUT) as r:
            if r.status_code == 422:
                r.read()
                raise ApiError(f"Question invalide : {r.json()['detail'][0]['msg']}")
            if r.status_code != 200:
                raise ApiError(f"Erreur de l'API (HTTP {r.status_code}).")
            for line in r.iter_lines():
                if line:
                    yield json.loads(line)
    except httpx.ConnectError as exc:
        raise ApiError(f"L'API est injoignable à {API_URL}. Lancez-la avec : uvicorn api.main:app --port 8000") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("L'API a mis trop de temps à répondre.") from exc


def source_link(source: dict) -> str:
    """Lien vers le PDF officiel, ouvert directement à la bonne page (#page=N)."""
    return f"{source['url']}#page={source['page']}" if source.get("url") else ""
