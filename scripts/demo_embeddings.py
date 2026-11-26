"""Démonstration pédagogique des embeddings.

1. Similarité entre paires de phrases : le sens compte, pas les mots.
2. Mini-moteur de recherche « à la main » : on compare une question à tous les
   segments du corpus et on garde les plus proches. C'est exactement ce que fera
   la base vectorielle à l'étape 4, en plus efficace.

Prérequis : python -m rag.embeddings
Usage :     python scripts/demo_embeddings.py
"""

import numpy as np

from rag.chunking import read_chunks
from rag.embeddings import cosine_similarity, embed_query, embed_texts, load_embeddings

print("=" * 70)
print("1. Similarité cosinus entre phrases")
print("=" * 70)
reference = "Mon mot de passe a été volé."
candidates = [
    "Mes identifiants ont été compromis.",           # même sens, autres mots
    "Un pirate a récupéré mes codes d'accès.",       # même sens, autres mots
    "J'ai oublié mon mot de passe.",                 # mêmes mots, autre sens
    "Comment sauvegarder mes photos ?",              # autre sujet (sécurité)
    "Quelle est la recette de la tarte aux pommes ?",  # hors sujet
]
vectors = embed_texts([f"query: {t}" for t in [reference, *candidates]])
scores = cosine_similarity(vectors[:1], vectors[1:])[0]
print(f"Référence : « {reference} »\n")
for text, score in sorted(zip(candidates, scores), key=lambda x: -x[1]):
    print(f"  {score:.3f}  {'█' * int((score - 0.7) * 100):<30} {text}")

print()
print("=" * 70)
print("2. Mini-moteur de recherche sur le corpus")
print("=" * 70)
chunks = {c.chunk_id: c for c in read_chunks()}
ids, matrix = load_embeddings()
for question in [
    "J'ai cliqué sur un lien bizarre dans un mail, que faire ?",
    "Mon ordinateur est bloqué et on me demande une rançon",
    "Combien de caractères pour un mot de passe solide ?",
]:
    scores = cosine_similarity(embed_query(question)[None, :], matrix)[0]
    print(f"\n❓ {question}")
    for rank, i in enumerate(np.argsort(-scores)[:3], start=1):
        c = chunks[ids[i]]
        extract = " ".join(c.text.split())[:110]
        print(f"  {rank}. [{scores[i]:.3f}] {c.title} (p.{c.page})\n       « {extract}… »")
