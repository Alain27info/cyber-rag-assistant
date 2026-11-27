"""Compare la vitesse des moteurs de génération sur de vrais prompts RAG.

Pour chaque configuration et chaque question, on mesure :
    - le temps avant le premier mot (TTFT, « time to first token ») : ce que
      l'utilisateur ressent avec le streaming ;
    - le temps total de génération ;
    - la longueur de la réponse.

Usage :
    python scripts/benchmark_llm.py                 # Ollama 1.5B et 3B
    python scripts/benchmark_llm.py --transformers  # ajoute PyTorch bf16 (lent)
"""

import sys
import time

from rag.generation import OllamaGenerator, TransformersGenerator, build_messages, prepare

QUESTIONS = [
    "Combien de caractères pour un bon mot de passe ?",
    "Que faire si mon compte en ligne a été piraté ?",
    "Que faire en premier si mon entreprise est touchée par un rançongiciel ?",
]


def measure(generator, messages) -> tuple[float, float, str]:
    start = time.perf_counter()
    first = None
    pieces = []
    for piece in generator.stream(messages):
        if first is None and piece.strip():
            first = time.perf_counter() - start
        pieces.append(piece)
    return first or 0.0, time.perf_counter() - start, "".join(pieces)


def main() -> None:
    prompts = [build_messages(q, prepare(q).passages) for q in QUESTIONS]
    configs = [("Ollama qwen2.5:1.5b (Q4)", OllamaGenerator("qwen2.5:1.5b")),
               ("Ollama qwen2.5:3b (Q4)", OllamaGenerator("qwen2.5:3b"))]
    if "--transformers" in sys.argv:
        configs.insert(0, ("Transformers Qwen2.5-1.5B (bf16)", TransformersGenerator()))

    print("| Moteur | 1er mot (moy.) | Réponse complète (moy.) | Vitesse |")
    print("|---|---:|---:|---:|")
    for name, gen in configs:
        measure(gen, prompts[0])  # échauffement : chargement du modèle en mémoire, non mesuré
        results = [measure(gen, p) for p in prompts]
        ttft = sum(r[0] for r in results) / len(results)
        total = sum(r[1] for r in results) / len(results)
        speed = ""
        if isinstance(gen, OllamaGenerator) and gen.last_stats.get("eval_duration"):
            s = gen.last_stats
            speed = f"{s['eval_count'] / (s['eval_duration'] / 1e9):.1f} tokens/s"
        print(f"| {name} | {ttft:.1f} s | {total:.1f} s | {speed} |", flush=True)


if __name__ == "__main__":
    main()
