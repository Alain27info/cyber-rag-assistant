"""Décompose le temps de réponse et mesure l'effet de chaque réglage.

Le temps d'une réponse se décompose en trois phases :
    1. recherche des passages (E5 + Chroma)           : < 0,5 s
    2. lecture du prompt par le LLM (« prefill »)      : proportionnelle au nombre
       de tokens du prompt (consignes + passages)
    3. écriture de la réponse (« decode »)             : proportionnelle au nombre
       de tokens générés, un token à la fois

Ollama renvoie des statistiques précises pour les phases 2 et 3, utilisées ici.

Usage :
    python scripts/benchmark_llm.py
"""

import time

from rag.generation import OllamaGenerator, build_messages, prepare

QUESTIONS = [
    "Combien de caractères pour un bon mot de passe ?",
    "Que faire si mon compte en ligne a été piraté ?",
    "Que faire en premier si mon entreprise est touchée par un rançongiciel ?",
]

# (nom, modèle, nombre de segments k, longueur maximale de la réponse en tokens)
CONFIGS = [
    ("Actuel : 3B, k=4, 300 tokens", "qwen2.5:3b", 4, 300),
    ("3B, k=3", "qwen2.5:3b", 3, 300),
    ("3B, réponse ≤ 150 tokens", "qwen2.5:3b", 4, 150),
    ("3B, k=3, ≤ 150 tokens", "qwen2.5:3b", 3, 150),
    ("1.5B, k=4, 300 tokens", "qwen2.5:1.5b", 4, 300),
    ("1.5B, k=3, ≤ 150 tokens", "qwen2.5:1.5b", 3, 150),
]


def run(gen: OllamaGenerator, messages, max_tokens: int) -> dict:
    start = time.perf_counter()
    first = None
    for piece in gen.stream(messages, max_new_tokens=max_tokens):
        if first is None and piece.strip():
            first = time.perf_counter() - start
    s = gen.last_stats
    return {
        "prompt_tokens": s["prompt_eval_count"],
        "prefill_s": s["prompt_eval_duration"] / 1e9,
        "gen_tokens": s["eval_count"],
        "decode_s": s["eval_duration"] / 1e9,
        "first": first or 0.0,
        "total": time.perf_counter() - start,
    }


def main() -> None:
    contexts = {k: [prepare(q, k=k).passages for q in QUESTIONS] for k in (3, 4)}
    print("| Configuration | Prompt (tokens) | Lecture | Réponse (tokens) | Écriture | 1er mot | Total |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, model, k, max_tokens in CONFIGS:
        gen = OllamaGenerator(model)
        run(gen, [{"role": "user", "content": "Bonjour"}], 1)  # échauffement : modèle chargé en mémoire
        rows = [run(gen, build_messages(q, p), max_tokens) for q, p in zip(QUESTIONS, contexts[k])]
        avg = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
        speed = avg["gen_tokens"] / avg["decode_s"]
        print(f"| {name} | {avg['prompt_tokens']:.0f} | {avg['prefill_s']:.1f} s ({avg['prompt_tokens'] / avg['prefill_s']:.0f} t/s) "
              f"| {avg['gen_tokens']:.0f} | {avg['decode_s']:.1f} s ({speed:.1f} t/s) | {avg['first']:.1f} s | **{avg['total']:.1f} s** |",
              flush=True)


if __name__ == "__main__":
    main()
