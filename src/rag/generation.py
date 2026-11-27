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

import time
from dataclasses import dataclass, field
from functools import lru_cache

from rag.config import LLM_MAX_NEW_TOKENS, LLM_MODEL, RELEVANCE_THRESHOLD, TOP_K
from rag.vectorstore import SearchResult

SYSTEM_PROMPT = """Tu es un assistant de cybersécurité pour les salariés d'une entreprise.
Tu réponds en français, de façon claire, concrète et concise.

Règles impératives :
- Réponds UNIQUEMENT à partir des sources fournies. N'invente rien.
- Cite les sources utilisées avec leur numéro entre crochets, par exemple [1] ou [2].
- Si les sources ne permettent pas de répondre, réponds exactement :
  « Je ne trouve pas cette information dans les documents à ma disposition. »
- Pour une marche à suivre, présente les étapes sous forme de liste."""

NO_ANSWER = "Je ne trouve pas cette information dans les documents à ma disposition."

# Consignes répétées APRÈS la question : un petit modèle tient davantage compte de
# ce qu'il a lu en dernier que du message système placé au début.
FINAL_INSTRUCTIONS = f"""Consignes : réponds uniquement avec les informations des sources ci-dessus,
en 5 points au maximum. Termine chaque point par le numéro de sa source entre crochets, par exemple [1].
Si les sources ne contiennent pas la réponse, réponds seulement : « {NO_ANSWER} »"""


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
    """Numérote les passages pour que le LLM puisse les citer : [1], [2]…"""
    blocks = []
    for i, p in enumerate(passages, start=1):
        text = " ".join(p.text.split())  # texte sur une ligne : prompt plus compact
        blocks.append(f"[{i}] {p.title} (page {p.page})\n{text}")
    return "\n\n".join(blocks)


def build_messages(question: str, passages: list[SearchResult]) -> list[dict[str, str]]:
    """Construit le dialogue envoyé au LLM (format « chat » system / user)."""
    user = f"Sources :\n\n{format_context(passages)}\n\nQuestion : {question}\n\n{FINAL_INSTRUCTIONS}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class Generator:
    """Charge le LLM une fois, puis génère des réponses."""

    def __init__(self, model_name: str = LLM_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # bfloat16 : 2 octets par paramètre au lieu de 4 -> mémoire divisée par 2.
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
        self.model.eval()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
        import torch

        # Le « chat template » met le dialogue au format exact vu à l'entraînement
        # (balises <|im_start|>system … <|im_end|>), puis ouvre le tour « assistant ».
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,          # décodage glouton : réponse déterministe, pas de « créativité »
                repetition_penalty=1.05,  # évite que le petit modèle tourne en boucle
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    return Generator()


def answer(question: str, k: int = TOP_K, threshold: float = RELEVANCE_THRESHOLD) -> Answer:
    """Pipeline RAG complet : recherche, garde-fou de pertinence, puis génération."""
    from rag.retrieval import get_retriever

    retriever = get_retriever()
    start = time.perf_counter()
    best_score = retriever.dense(question, n=1)[0][1]
    passages = retriever.retrieve(question, k=k)
    retrieval_seconds = time.perf_counter() - start

    # Garde-fou : si même le meilleur passage est peu similaire à la question,
    # le corpus ne traite probablement pas le sujet. On ne sollicite pas le LLM,
    # qui risquerait d'inventer une réponse (et on économise ~1 minute).
    if best_score < threshold:
        return Answer(question, NO_ANSWER, [], retrieval_seconds, 0.0, best_score, refused=True)

    start = time.perf_counter()
    text = get_generator().generate(build_messages(question, passages))
    generation_seconds = time.perf_counter() - start

    return Answer(question, text, passages, retrieval_seconds, generation_seconds, best_score)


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
