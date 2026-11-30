"""Évaluation de bout en bout des réponses générées (recherche + LLM).

Pour chaque question de eval/answer_questions.jsonl, on génère la réponse avec
le pipeline complet, puis on calcule les métriques de rag.evaluation.

Usage :
    python eval/evaluate_answers.py                     # moteur de config.py
    python eval/evaluate_answers.py --rescore FICHIER   # recalcule les métriques
                                                        # d'un fichier existant
Sortie : eval/results/answers_<moteur>.jsonl (réponse + métriques par question)
"""

import json
import sys
import time
from pathlib import Path

from rag.config import ANSWER_MAX_POINTS, LLM_BACKEND, LLM_MAX_NEW_TOKENS, LLM_MODEL, OLLAMA_MODEL, TOP_K
from rag.evaluation import citation_check, fact_recall, forbidden_hits, llm_refused, unsupported_numbers
from rag.generation import FINAL_INSTRUCTIONS, NO_ANSWER, PROMPT_VERSION, answer, prepare

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = {q["id"]: q for q in map(json.loads, (EVAL_DIR / "answer_questions.jsonl").open(encoding="utf-8"))}
RESULTS_DIR = EVAL_DIR / "results"


def score(q: dict, text: str, sources: list, refused: bool, best_score: float, seconds: float) -> dict:
    """Calcule toutes les métriques d'une réponse."""
    source_texts = [s.text for s in sources]
    has_cit, invalid_cit = citation_check(text, len(sources))
    return {
        "id": q["id"],
        "question": q["question"],
        "answer": text,
        "refused": refused,
        "llm_refused": not refused and llm_refused(text, NO_ANSWER),
        "best_score": round(best_score, 4),
        "expected_doc_retrieved": any(q["expected_doc"] in s.chunk_id for s in sources),
        "fact_recall": fact_recall(text, q["facts"]),
        "forbidden_hits": forbidden_hits(text, q["forbidden"]),
        # Les nombres de la question et de nos consignes (« 5 points ») sont autorisés.
        "unsupported_numbers": unsupported_numbers(text, source_texts, q["question"] + " " + FINAL_INSTRUCTIONS),
        "has_citation": has_cit,
        "invalid_citations": invalid_cit,
        "generation_seconds": round(seconds, 1),
    }


def summarize(rows: list[dict]) -> None:
    n = len(rows)
    pct = lambda k: sum(bool(r[k]) for r in rows) / n  # noqa: E731
    print("\n| Métrique | Valeur |")
    print("|---|---:|")
    print(f"| Bonne fiche parmi les sources | {pct('expected_doc_retrieved'):.0%} |")
    print(f"| Faits clés présents (moyenne) | {sum(r['fact_recall'] for r in rows) / n:.0%} |")
    print(f"| Réponses complètes (tous les faits) | {sum(r['fact_recall'] == 1 for r in rows) / n:.0%} |")
    print(f"| Réponses avec un nombre absent des sources | {pct('unsupported_numbers'):.0%} |")
    print(f"| Réponses avec une erreur connue | {pct('forbidden_hits'):.0%} |")
    print(f"| Réponses avec au moins une citation | {pct('has_citation'):.0%} |")
    print(f"| Réponses avec une citation invalide | {pct('invalid_citations'):.0%} |")
    print(f"| Refus à tort par le garde-fou | {pct('refused'):.0%} |")
    print(f"| Refus à tort par le LLM | {pct('llm_refused'):.0%} |")
    print(f"| Temps de génération moyen | {sum(r['generation_seconds'] for r in rows) / n:.0f} s |")

    print("\nProblèmes détectés :")
    for r in rows:
        issues = []
        if r["fact_recall"] < 1:
            issues.append(f"faits {r['fact_recall']:.0%}")
        if r["unsupported_numbers"]:
            issues.append(f"nombres absents des sources {r['unsupported_numbers']}")
        if r["forbidden_hits"]:
            issues.append("erreur connue")
        if not r["has_citation"]:
            issues.append("sans citation")
        if r["invalid_citations"]:
            issues.append(f"citation invalide {r['invalid_citations']}")
        if not r["expected_doc_retrieved"]:
            issues.append("bonne fiche non retrouvée")
        if r["refused"]:
            issues.append("refusée par le garde-fou")
        if r["llm_refused"]:
            issues.append("refusée par le LLM")
        if issues:
            print(f"  {r['id']} {r['question']}\n      -> {', '.join(issues)}")


def rescore(path: Path) -> None:
    """Recalcule les métriques sans régénérer : la recherche est déterministe,
    on retrouve donc exactement les sources utilisées lors de la génération."""
    rows = []
    for old in map(json.loads, path.open(encoding="utf-8")):
        q = QUESTIONS[old["id"]]
        ctx = prepare(q["question"])
        rows.append(score(q, old["answer"], ctx.passages, old["refused"], ctx.best_score, old["generation_seconds"]))
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Métriques recalculées : {path.name}")
    summarize(rows)


def main() -> None:
    if "--rescore" in sys.argv:
        rescore(Path(sys.argv[sys.argv.index("--rescore") + 1]))
        return
    model = OLLAMA_MODEL if LLM_BACKEND == "ollama" else LLM_MODEL.split("/")[-1]
    # Les réglages par défaut gardent le nom court ; les autres sont indiqués dans le nom.
    settings = "" if (TOP_K, LLM_MAX_NEW_TOKENS, ANSWER_MAX_POINTS) == (4, 300, 5) else         f"_k{TOP_K}-tok{LLM_MAX_NEW_TOKENS}-pts{ANSWER_MAX_POINTS}"
    out = RESULTS_DIR / f"answers_{LLM_BACKEND}_{model.replace(':', '-')}_prompt-{PROMPT_VERSION}{settings}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Moteur : {LLM_BACKEND} / {model} | prompt {PROMPT_VERSION} | k={TOP_K}, "
          f"{LLM_MAX_NEW_TOKENS} tokens max, {ANSWER_MAX_POINTS} points max")
    rows = []
    start = time.perf_counter()
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(QUESTIONS.values(), start=1):
            ans = answer(q["question"])
            row = score(q, ans.text, ans.sources, ans.refused, ans.best_score, ans.generation_seconds)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()  # résultats conservés même si l'exécution est interrompue
            print(f"[{i}/{len(QUESTIONS)}] {row['id']} faits={row['fact_recall']:.0%} ({row['generation_seconds']} s)", flush=True)
    print(f"\nDurée totale : {(time.perf_counter() - start) / 60:.1f} min → {out.name}")
    summarize(rows)


if __name__ == "__main__":
    main()
