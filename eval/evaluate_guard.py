"""Évaluation du garde-fou de pertinence sur des questions NOUVELLES.

Le seuil (config.RELEVANCE_THRESHOLD) a été fixé à l'étape 6 à partir des 30
questions de recherche et de 8 questions hors sujet. Le mesurer sur ces mêmes
questions serait tricher : on l'évalue ici sur 24 questions jamais vues
(eval/guard_questions.jsonl), 12 couvertes par le corpus et 12 hors corpus.

Pas de LLM nécessaire : le garde-fou intervient avant la génération.

Usage : python eval/evaluate_guard.py
"""

import json
from pathlib import Path

from rag.config import RELEVANCE_THRESHOLD
from rag.embeddings import embed_texts
from rag.vectorstore import get_collection, search_by_vector

QUESTIONS = [json.loads(line) for line in Path(__file__).with_name("guard_questions.jsonl").open(encoding="utf-8")]


def main() -> None:
    collection = get_collection()
    vectors = embed_texts([f"query: {q['question']}" for q in QUESTIONS])
    rows = []
    for q, v in zip(QUESTIONS, vectors):
        score = search_by_vector(v, k=1, collection=collection)[0].score
        rows.append((q["question"], q["in_corpus"], score, score >= RELEVANCE_THRESHOLD))

    tp = sum(inc and acc for _, inc, _, acc in rows)          # bonne question acceptée
    fn = sum(inc and not acc for _, inc, _, acc in rows)      # bonne question refusée à tort
    tn = sum(not inc and not acc for _, inc, _, acc in rows)  # hors sujet refusée
    fp = sum(not inc and acc for _, inc, _, acc in rows)      # hors sujet acceptée à tort

    print(f"Seuil : {RELEVANCE_THRESHOLD}\n")
    print("|  | Acceptée | Refusée |")
    print("|---|---:|---:|")
    print(f"| Couverte par le corpus | {tp} | {fn} |")
    print(f"| Hors corpus | {fp} | {tn} |")
    print(f"\nExactitude : {(tp + tn) / len(rows):.0%}")
    print("\nDétail (score du meilleur passage) :")
    for question, inc, score, acc in sorted(rows, key=lambda r: -r[2]):
        ok = "✓" if inc == acc else "✗"
        print(f"  {ok} {score:.3f} {'[corpus]' if inc else '[hors]  '} {'acceptée' if acc else 'refusée '}  {question}")


if __name__ == "__main__":
    main()
