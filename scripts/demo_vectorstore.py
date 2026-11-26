"""Démonstration pédagogique de la base vectorielle.

1. Persistance : on rouvre l'index sauvegardé sur disque, sans rien recalculer.
2. Exactitude : HNSW (approximatif) renvoie-t-il les mêmes résultats que la
   recherche exhaustive de l'étape 3 ?
3. Passage à l'échelle : recherche exhaustive vs HNSW sur 100 000 vecteurs
   (vitesse et rappel).
4. Filtrage par métadonnées.

Prérequis : python -m rag.embeddings && python -m rag.vectorstore
Usage :     python scripts/demo_vectorstore.py
"""

import tempfile
import time
from pathlib import Path

import numpy as np

from rag.embeddings import embed_query, load_embeddings
from rag.vectorstore import get_client, get_collection, search_by_vector

QUESTIONS = [
    "J'ai cliqué sur un lien bizarre dans un mail, que faire ?",
    "Mon ordinateur est bloqué et on me demande une rançon",
    "Combien de caractères pour un mot de passe solide ?",
    "Faut-il installer les mises à jour de son téléphone ?",
    "Puis-je utiliser mon ordinateur pro pour mes affaires perso ?",
]

print("1. Persistance")
collection = get_collection()
print(f"   Index rouvert depuis le disque : {collection.count()} vecteurs\n")

print("2. Chroma (HNSW) vs recherche exhaustive (top 4)")
ids, matrix = load_embeddings()
for q in QUESTIONS:
    qv = embed_query(q)
    exact = [ids[i] for i in np.argsort(-(matrix @ qv))[:4]]
    hnsw = [r.chunk_id for r in search_by_vector(qv, k=4, collection=collection)]
    print(f"   {'identique ✓' if exact == hnsw else 'DIFFÉRENT ✗'}  {q}")

print("\n3. Passage à l'échelle : 100 000 vecteurs de dimension 384")
# Données synthétiques organisées en 2 000 « thèmes », comme de vrais embeddings
# qui se regroupent par sujet. Des vecteurs purement aléatoires seraient le pire
# cas pour HNSW : en grande dimension, ils sont tous à peu près équidistants.
rng = np.random.default_rng(0)
centers = rng.standard_normal((2_000, 384)).astype(np.float32)
big = centers[rng.integers(0, 2_000, 100_000)] + 0.3 * rng.standard_normal((100_000, 384)).astype(np.float32)
big /= np.linalg.norm(big, axis=1, keepdims=True)
queries = big[rng.integers(0, 100_000, 50)] + 0.05 * rng.standard_normal((50, 384)).astype(np.float32)

# Dossier temporaire créé à la main : sous Windows, Chroma garde ses fichiers
# ouverts jusqu'à la fin du programme, on ne peut donc pas le supprimer avant.
tmp = Path(tempfile.mkdtemp(prefix="cyberrag_bench_"))
client = get_client(tmp)
col = client.create_collection("bench", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
t = time.perf_counter()
for s in range(0, len(big), 5000):
    col.add(ids=[str(i) for i in range(s, s + 5000)], embeddings=big[s : s + 5000])
print(f"   construction de l'index HNSW : {time.perf_counter() - t:.1f} s (une seule fois)")

t = time.perf_counter()
exact = [set(map(str, np.argsort(-(big @ q))[:4])) for q in queries]
t_exact = (time.perf_counter() - t) / len(queries) * 1000
print(f"   recherche exhaustive         : {t_exact:6.1f} ms/question, rappel 100 %")

# Réglage par défaut de Chroma : ef_search = 100 (nombre de candidats explorés
# dans le graphe ; plus il est grand, plus la recherche est précise et lente).
t = time.perf_counter()
approx = [set(col.query(query_embeddings=[q], n_results=4)["ids"][0]) for q in queries]
t_hnsw = (time.perf_counter() - t) / len(queries) * 1000
recall = np.mean([len(e & a) / 4 for e, a in zip(exact, approx)])
print(f"   recherche HNSW               : {t_hnsw:6.1f} ms/question, rappel {recall:.0%}")

print("\n4. Filtrage par métadonnées : « mot de passe » dans la fiche Piratage de compte uniquement")
for r in search_by_vector(embed_query("Que faire avec mon mot de passe ?"), k=2, where={"doc_id": "cm_piratage_compte"}):
    print(f"   [{r.score:.3f}] {r.title} (p.{r.page}) « {' '.join(r.text.split())[:80]}… »")

print(f"\n(index de test laissé dans {tmp}, supprimable à la main)")
