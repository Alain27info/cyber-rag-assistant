"""Étape 7 — API REST de l'assistant (FastAPI).

Une API expose le pipeline RAG sur le réseau : n'importe quelle application
(interface web, Teams, script…) peut poser une question en envoyant une
requête HTTP et recevoir la réponse au format JSON.

Routes :
    GET  /health   état du service (les modèles sont-ils chargés ?)
    POST /search   recherche des passages seule (rapide, sans LLM)
    POST /ask      pipeline complet : recherche + génération
    GET  /docs     documentation interactive générée automatiquement (Swagger)

Lancement :
    uvicorn api.main:app --port 8000
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

import json

from fastapi import FastAPI
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag.config import TOP_K

# --------------------------------------------------------------------------- #
# Schémas : la forme exacte des données échangées (validées par Pydantic)
# --------------------------------------------------------------------------- #
class QuestionIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["Que faire si j'ai cliqué sur un lien d'hameçonnage ?"])
    k: int = Field(TOP_K, ge=1, le=10, description="Nombre de segments à récupérer")


class SourceOut(BaseModel):
    number: int = Field(..., description="Numéro cité dans la réponse : [1], [2]…")
    title: str
    page: int
    url: str
    excerpt: str


class AskOut(BaseModel):
    question: str
    answer: str
    refused: bool = Field(..., description="True si la question est jugée hors du corpus (LLM non appelé)")
    best_score: float
    sources: list[SourceOut]
    retrieval_seconds: float
    generation_seconds: float


class SearchOut(BaseModel):
    question: str
    sources: list[SourceOut]
    seconds: float


class HealthOut(BaseModel):
    status: str
    models_loaded: bool


# --------------------------------------------------------------------------- #
# Chargement des modèles au démarrage
# --------------------------------------------------------------------------- #
# Charger E5 + Qwen prend de 10 à 60 s et environ 4 Go de RAM. On le fait UNE
# fois au démarrage du serveur (« lifespan »), pas à chaque question.
# CYBERRAG_SKIP_WARMUP=1 désactive ce chargement (utile pour les tests).
state = {"models_loaded": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("CYBERRAG_SKIP_WARMUP") != "1":
        from rag.generation import get_generator
        from rag.retrieval import get_retriever

        from rag.embeddings import embed_query

        get_retriever()
        # E5 est chargé à son premier usage : on le force ici, sinon la première
        # question paierait ce chargement (plusieurs secondes).
        embed_query("échauffement")
        # Une génération d'un seul token force le chargement du LLM en mémoire
        # (pour Ollama, sinon il serait chargé à la première vraie question).
        get_generator().generate([{"role": "user", "content": "Bonjour"}], max_new_tokens=1)
        state["models_loaded"] = True
    yield


app = FastAPI(
    title="CyberRAG",
    description="Assistant de cybersécurité qui répond à partir des fiches de cybermalveillance.gouv.fr et cite ses sources.",
    version="0.1.0",
    lifespan=lifespan,
)

# Un seul LLM en mémoire, qui occupe déjà tous les cœurs du processeur : deux
# générations simultanées se ralentiraient mutuellement. Le verrou les fait
# passer l'une après l'autre.
generation_lock = threading.Lock()


# Fonctions du pipeline, isolées pour pouvoir être remplacées dans les tests.
def run_answer(question: str, k: int):
    from rag.generation import answer

    with generation_lock:
        return answer(question, k=k)


def run_answer_stream(question: str, k: int):
    from rag.generation import answer_stream

    with generation_lock:
        yield from answer_stream(question, k=k)


def run_search(question: str, k: int):
    from rag.retrieval import retrieve

    return retrieve(question, k=k)


def to_sources(passages) -> list[SourceOut]:
    return [
        SourceOut(number=i, title=p.title, page=p.page, url=p.url, excerpt=" ".join(p.text.split())[:300])
        for i, p in enumerate(passages, start=1)
    ]


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
# Routes déclarées avec « def » (et non « async def ») : FastAPI les exécute dans
# un thread séparé, ce qui évite qu'un calcul long bloque tout le serveur.
@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health", response_model=HealthOut, summary="État du service")
def health() -> HealthOut:
    return HealthOut(status="ok", models_loaded=state["models_loaded"])


@app.post("/search", response_model=SearchOut, summary="Rechercher les passages pertinents (sans LLM)")
def search(body: QuestionIn) -> SearchOut:
    start = time.perf_counter()
    passages = run_search(body.question, body.k)
    return SearchOut(question=body.question, sources=to_sources(passages), seconds=round(time.perf_counter() - start, 3))


@app.post("/ask/stream", summary="Poser une question, réponse envoyée au fil de la génération (NDJSON)")
def ask_stream(body: QuestionIn) -> StreamingResponse:
    """Streaming : une ligne JSON par événement, envoyée dès qu'elle est prête.

    {"type": "context", "refused": …, "best_score": …, "sources": […]}
    {"type": "token", "text": "…"}          (répété au fil de la génération)
    {"type": "done", "generation_seconds": …}

    Le temps total ne change pas, mais les premiers mots s'affichent en
    quelques secondes au lieu d'attendre la réponse complète.
    """

    def events():
        for event in run_answer_stream(body.question, body.k):
            if event["type"] == "context":
                event = {
                    "type": "context",
                    "refused": event["refused"],
                    "best_score": round(event["best_score"], 4),
                    "retrieval_seconds": round(event["retrieval_seconds"], 2),
                    "sources": [s.model_dump() for s in to_sources(event["passages"])],
                }
            elif event["type"] == "done":
                event = {"type": "done", "generation_seconds": round(event["generation_seconds"], 2)}
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/ask", response_model=AskOut, summary="Poser une question : réponse sourcée générée par le LLM")
def ask(body: QuestionIn) -> AskOut:
    ans = run_answer(body.question, body.k)
    return AskOut(
        question=ans.question,
        answer=ans.text,
        refused=ans.refused,
        best_score=round(ans.best_score, 4),
        sources=to_sources(ans.sources),
        retrieval_seconds=round(ans.retrieval_seconds, 2),
        generation_seconds=round(ans.generation_seconds, 2),
    )
