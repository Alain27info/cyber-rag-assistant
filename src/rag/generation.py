"""Étape 6 — Génération de la réponse avec un LLM (le « G » de RAG).

Le pipeline complet :
    question -> recherche des passages (étape 5) -> PROMPT -> LLM -> réponse + sources

Le prompt est l'élément clé. Il contient :
    1. des CONSIGNES (message « system ») : répondre uniquement à partir des
       sources, citer les sources [1], [2]…, dire « je ne sais pas » si
       l'information n'y figure pas ;
    2. le CONTEXTE : les passages retrouvés, numérotés, avec leur titre ;
    3. la QUESTION de l'utilisateur.

Le LLM ne « sait » rien de nos fiches : il lit le contexte fourni et reformule.
C'est ce qui limite les hallucinations et permet de citer les sources.

Modèle : Qwen2.5-1.5B-Instruct (Alibaba, licence Apache 2.0)
    - 1,5 milliard de paramètres, multilingue (dont le français) ;
    - « Instruct » : affiné pour suivre des consignes dans un format de dialogue ;
    - assez petit pour tourner sur un processeur (≈ 3 Go en bfloat16).

Usage :
    python -m rag.generation "Que faire si je reçois un mail d'hameçonnage ?"
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Thread

from rag.config import (
    ANSWER_MAX_POINTS,
    LLM_BACKEND,
    LLM_MAX_NEW_TOKENS,
    LLM_MODEL,
    OLLAMA_MODEL,
    OLLAMA_URL,
    RELEVANCE_THRESHOLD,
    TOP_K,
)
from rag.vectorstore import SearchResult

# Version du prompt, reportée dans les fichiers de résultats d'évaluation.
#   v2 : citations [n], refus « si les sources ne contiennent pas la réponse »
#   v3 : adapté à qwen2.5:3b, qui (1) confondait [n] avec la numérotation de sa
#        liste et (2) refusait trop souvent. Citations « (source n) », refus
#        réservé au cas où AUCUNE source ne parle du sujet.
#   v4 : la réponse directe (chiffre, nom, oui/non) n'est demandée que si la
#        question en appelle une ; v3 produisait « 1. Non » sur des questions
#        ouvertes (« Comment sécuriser mon Wi-Fi ? »).
PROMPT_VERSION = "v4"

NO_ANSWER = "Je ne trouve pas cette information dans les documents à ma disposition."

SYSTEM_PROMPT = f"""Tu es un assistant de cybersécurité pour les salariés d'une entreprise.
Tu réponds en français, de façon claire, concrète et concise.

Règles :
- Utilise uniquement les informations des sources fournies. N'ajoute aucun conseil qui n'y figure pas.
- Indique la source de chaque information entre parenthèses, par exemple (source 1).
- Si une source contient ne serait-ce qu'une partie de la réponse, utilise-la.
- Seulement si AUCUNE source ne parle du sujet de la question, réponds exactement :
  « {NO_ANSWER} »"""

# Consignes répétées APRÈS la question : un petit modèle tient davantage compte de
# ce qu'il a lu en dernier que du message système placé au début.
FINAL_INSTRUCTIONS = f"""Consignes : réponds à la question à partir des sources ci-dessus.
Si la question attend une réponse courte (un chiffre, un nom, un oui ou un non), donne-la d'abord en une phrase.
Sinon, commence directement par la liste.
Présente au plus {ANSWER_MAX_POINTS} points sous forme de liste numérotée « 1. », « 2. »…
Termine chaque point par sa source entre parenthèses, par exemple (source 1)."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[SearchResult] = field(default_factory=list)
    retrieval_seconds: float = 0.0
    generation_seconds: float = 0.0
    best_score: float = 0.0  # similarité cosinus du meilleur passage
    refused: bool = False    # True si le garde-fou de pertinence a bloqué la question


def format_context(passages: list[SearchResult]) -> str:
    """Numérote les passages pour que le LLM puisse les citer : (source 1)…"""
    blocks = []
    for i, p in enumerate(passages, start=1):
        text = " ".join(p.text.split())  # texte sur une ligne : prompt plus compact
        blocks.append(f"Source {i} : {p.title} (page {p.page})\n{text}")
    return "\n\n".join(blocks)


def build_messages(question: str, passages: list[SearchResult]) -> list[dict[str, str]]:
    """Construit le dialogue envoyé au LLM (format « chat » system / user)."""
    user = f"Sources :\n\n{format_context(passages)}\n\nQuestion : {question}\n\n{FINAL_INSTRUCTIONS}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- #
# Moteurs de génération interchangeables
# --------------------------------------------------------------------------- #
# Les deux moteurs ont la même interface : stream(messages) renvoie la réponse
# morceau par morceau (streaming), generate(messages) la renvoie en entier.
class Generator:
    def stream(self, messages: list[dict[str, str]], max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> Iterator[str]:
        raise NotImplementedError

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
        return "".join(self.stream(messages, max_new_tokens)).strip()


class TransformersGenerator(Generator):
    """Hugging Face Transformers + PyTorch, poids en bfloat16 (≈ 5 tokens/s sur CPU)."""

    def __init__(self, model_name: str = LLM_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # bfloat16 : 2 octets par paramètre au lieu de 4 -> mémoire divisée par 2.
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
        self.model.eval()

    def stream(self, messages, max_new_tokens=LLM_MAX_NEW_TOKENS):
        import torch
        from transformers import TextIteratorStreamer

        # Le « chat template » met le dialogue au format exact vu à l'entraînement
        # (balises <|im_start|>system … <|im_end|>), puis ouvre le tour « assistant ».
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # décodage glouton : réponse déterministe, pas de « créativité »
            repetition_penalty=1.05,  # évite que le petit modèle tourne en boucle
            streamer=streamer,
        )
        # La génération tourne dans un thread ; le streamer nous passe les mots au fil de l'eau.
        thread = Thread(target=lambda: torch.inference_mode()(self.model.generate)(**kwargs))
        thread.start()
        yield from streamer
        thread.join()


class OllamaGenerator(Generator):
    """Ollama (llama.cpp) : modèle quantifié en 4 bits, noyaux optimisés pour CPU.

    Ollama tourne comme un service local (http://localhost:11434) ; on lui envoie
    le même dialogue system/user et il renvoie la réponse en streaming (une ligne
    JSON par morceau). Le dernier message contient des statistiques de vitesse.
    """

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL):
        self.model, self.url = model, url
        self.last_stats: dict = {}

    def stream(self, messages, max_new_tokens=LLM_MAX_NEW_TOKENS):
        import httpx

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",  # garde le modèle en mémoire entre deux questions
            "options": {
                "temperature": 0,  # équivalent du décodage glouton : réponse déterministe
                "num_predict": max_new_tokens,
                "repeat_penalty": 1.05,
                "num_ctx": 4096,   # fenêtre de contexte (prompt + réponse), en tokens
            },
        }
        with httpx.stream("POST", f"{self.url}/api/chat", json=payload, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("done"):
                    self.last_stats = chunk
                    break
                yield chunk["message"]["content"]


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    return OllamaGenerator() if LLM_BACKEND == "ollama" else TransformersGenerator()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@dataclass
class Context:
    """Résultat de la phase « recherche + garde-fou », avant la génération."""

    passages: list[SearchResult]
    best_score: float
    retrieval_seconds: float
    refused: bool


def prepare(question: str, k: int = TOP_K, threshold: float = RELEVANCE_THRESHOLD) -> Context:
    from rag.retrieval import get_retriever

    retriever = get_retriever()
    start = time.perf_counter()
    best_score = retriever.dense(question, n=1)[0][1]
    passages = retriever.retrieve(question, k=k)
    # Garde-fou : si même le meilleur passage est peu similaire à la question,
    # le corpus ne traite probablement pas le sujet. On ne sollicite pas le LLM,
    # qui risquerait d'inventer une réponse.
    refused = best_score < threshold
    return Context([] if refused else passages, best_score, time.perf_counter() - start, refused)


def answer(question: str, k: int = TOP_K, threshold: float = RELEVANCE_THRESHOLD) -> Answer:
    """Pipeline RAG complet : recherche, garde-fou de pertinence, puis génération."""
    ctx = prepare(question, k, threshold)
    if ctx.refused:
        return Answer(question, NO_ANSWER, [], ctx.retrieval_seconds, 0.0, ctx.best_score, refused=True)
    start = time.perf_counter()
    text = get_generator().generate(build_messages(question, ctx.passages))
    return Answer(question, text, ctx.passages, ctx.retrieval_seconds, time.perf_counter() - start, ctx.best_score)


def answer_stream(question: str, k: int = TOP_K, threshold: float = RELEVANCE_THRESHOLD) -> Iterator[dict]:
    """Même pipeline, en streaming : une suite d'événements.

    {"type": "context", ...}  sources, score, refus éventuel (immédiat)
    {"type": "token", "text"} morceaux de réponse, au fil de la génération
    {"type": "done", ...}     temps de génération
    """
    ctx = prepare(question, k, threshold)
    yield {"type": "context", "passages": ctx.passages, "best_score": ctx.best_score,
           "retrieval_seconds": ctx.retrieval_seconds, "refused": ctx.refused}
    start = time.perf_counter()
    if ctx.refused:
        yield {"type": "token", "text": NO_ANSWER}
    else:
        for piece in get_generator().stream(build_messages(question, ctx.passages)):
            yield {"type": "token", "text": piece}
    yield {"type": "done", "generation_seconds": time.perf_counter() - start}


def print_answer(ans: Answer) -> None:
    print(f"❓ {ans.question}\n")
    print(ans.text)
    if ans.sources:
        print("\n📚 Sources :")
        for i, s in enumerate(ans.sources, start=1):
            print(f"  [{i}] {s.title}, page {s.page} — {s.url}")
    guard = " (sous le seuil : LLM non appelé)" if ans.refused else ""
    print(f"\n🎯 score du meilleur passage {ans.best_score:.3f}{guard}")
    print(f"⏱ recherche {ans.retrieval_seconds:.1f} s | génération {ans.generation_seconds:.1f} s")


if __name__ == "__main__":
    import sys

    print_answer(answer(" ".join(sys.argv[1:]) or "Que faire si je reçois un mail d'hameçonnage ?"))
