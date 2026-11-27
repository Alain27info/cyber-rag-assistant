"""Démonstration pédagogique de la génération.

1. Le même LLM SANS RAG (il répond de mémoire) puis AVEC RAG (il lit nos fiches).
2. Une question hors du corpus : l'assistant doit refuser de répondre.

Usage : python scripts/demo_generation.py
"""

from rag.generation import answer, get_generator, print_answer

QUESTION = "Que faire si j'ai cliqué sur un lien dans un mail d'hameçonnage et donné mon mot de passe ?"

print("=" * 72)
print("1a. SANS RAG : le LLM répond de mémoire, sans source")
print("=" * 72)
no_rag = get_generator().generate(
    [
        {"role": "system", "content": "Tu es un assistant de cybersécurité. Réponds en français, de façon concise."},
        {"role": "user", "content": QUESTION},
    ]
)
print(f"❓ {QUESTION}\n\n{no_rag}\n")

print("=" * 72)
print("1b. AVEC RAG : le LLM répond à partir des fiches retrouvées")
print("=" * 72)
print_answer(answer(QUESTION))

print()
print("=" * 72)
print("2. Question hors corpus : l'assistant doit dire qu'il ne sait pas")
print("=" * 72)
print_answer(answer("Comment configurer le pare-feu d'un routeur Cisco ?"))
