"""Évaluation de la recherche sur le jeu de questions eval/retrieval_questions.jsonl.

Pour chaque question, on connaît la (ou les) fiche(s) qui contiennent la réponse.
On regarde à quel rang apparaît le premier segment issu d'une de ces fiches.

Métriques :
    Hit@1  : % de questions dont le 1er résultat vient d'une bonne fiche.
    Hit@4  : % de questions avec au moins une bonne fiche dans les 4 premiers
             résultats (TOP_K = 4 passages seront donnés au LLM).
    MRR    : Mean Reciprocal Rank, moyenne de 1/rang de la première bonne
             réponse (1 = toujours premier, 0,5 = en moyenne deuxième…).

Usage :
    python eval/evaluate_retrieval.py
"""

import json
from pathlib import Path

from rag.embeddings import embed_texts
from rag.retrieval import Retriever

QUESTIONS_FILE = Path(__file__).with_name("retrieval_questions.jsonl")
METHODS = ["dense", "bm25", "hybrid"]
K = 4


def first_relevant_rank(ranked_ids: list[str], retriever: Retriever, expected: set[str]) -> int | None:
    for rank, cid in enumerate(ranked_ids, start=1):
        if retriever.chunks[cid].doc_id in expected:
            return rank
    return None


def main() -> None:
    questions = [json.loads(line) for line in QUESTIONS_FILE.open(encoding="utf-8")]
    retriever = Retriever()
    # On vectorise toutes les questions d'un coup (plus rapide qu'une par une).
    vectors = embed_texts([f"query: {q['question']}" for q in questions])

    ranks = {m: [] for m in METHODS}
    for q, vec in zip(questions, vectors):
        for m in METHODS:
            ids = retriever.ranked_ids(q["question"], m, query_vector=vec)
            ranks[m].append(first_relevant_rank(ids, retriever, set(q["expected_docs"])))

    n = len(questions)
    print(f"{n} questions\n")
    print(f"| Méthode | Hit@1 | Hit@{K} | MRR |")
    print("|---|---:|---:|---:|")
    for m in METHODS:
        r = ranks[m]
        hit1 = sum(x == 1 for x in r) / n
        hitk = sum(x is not None and x <= K for x in r) / n
        mrr = sum(1 / x for x in r if x) / n
        print(f"| {m} | {hit1:.0%} | {hitk:.0%} | {mrr:.2f} |")

    print("\nQuestions ratées (bonne fiche absente du top 4) :")
    for m in METHODS:
        for q, rank in zip(questions, ranks[m]):
            if rank is None or rank > K:
                print(f"  [{m:<6}] rang {rank or '>20'} : {q['question']}")


if __name__ == "__main__":
    main()
