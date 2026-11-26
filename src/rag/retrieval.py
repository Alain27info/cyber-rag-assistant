"""Étape 5 — Recherche des passages pertinents (retrieval).

Trois méthodes sont disponibles et comparées sur un jeu de questions de test
(eval/evaluate_retrieval.py) :

1. « dense » : recherche sémantique par embeddings (étapes 3 et 4).
   Forte sur le SENS (« lien bizarre dans un mail » -> hameçonnage), mais
   peut rater un mot précis et rare (« IMEI », « Signal Spam »).

2. « bm25 » : recherche lexicale par mots-clés, l'algorithme classique des
   moteurs de recherche. Un mot compte d'autant plus qu'il est fréquent dans le
   segment et RARE dans le corpus. Fort sur les termes exacts, aveugle aux
   synonymes.

3. « hybrid » : combine les deux classements par Reciprocal Rank Fusion (RRF).
   Chaque segment reçoit 1 / (60 + rang) pour chaque méthode, et on additionne.
   On fusionne des RANGS et non des scores, car les scores cosinus (0,75-1) et
   BM25 (0-30) ne sont pas sur la même échelle.

Résultat sur 30 questions : dense et hybride sont à égalité (Hit@1 90 %,
Hit@4 100 %). À performance égale, on garde la plus simple : « dense » par
défaut (config.RETRIEVAL_METHOD). L'hybride reste disponible.

Post-traitement : les segments voisins d'une même page (fréquents à cause du
chevauchement) sont fusionnés en un seul passage continu, sans texte en double.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from rag.chunking import Chunk, read_chunks
from rag.config import RETRIEVAL_METHOD, TOP_K
from rag.vectorstore import SearchResult, get_collection

CANDIDATES = 20  # nombre de candidats récupérés par chaque méthode avant fusion
RRF_K = 60       # constante standard de la Reciprocal Rank Fusion

# Mots très fréquents sans valeur pour la recherche (« mots vides »).
STOPWORDS = set(
    """a au aux avec ce ces cet cette d de des du elle en est et etre il ils je l la le les leur lui ma mais me
    mes mon n ne nos notre nous on ou par pas pour qu que qui s sa se ses son sur t ta te tes ton tu un une vos
    votre vous y c j m quel quelle quels quelles comment faut faire peut puis est-ce ai as avez sont plus tres""".split()
)


# --------------------------------------------------------------------------- #
# Recherche lexicale BM25
# --------------------------------------------------------------------------- #
def strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents, sans mots vides, pluriels simplifiés.

    « Les Mots de Passe » -> ["mot", "passe"]
    """
    words = re.findall(r"[a-z0-9]+", strip_accents(text.lower()))
    tokens = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        if len(w) > 3 and w[-1] in "sx":  # racinisation très légère : pluriels
            w = w[:-1]
        tokens.append(w)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunk_ids = [c.chunk_id for c in chunks]
        # On indexe aussi le titre, comme pour les embeddings (en-tête contextuel).
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in chunks])

    def search(self, question: str, n: int = CANDIDATES) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(self.chunk_ids[i], float(scores[i])) for i in best if scores[i] > 0]


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fusionne plusieurs classements : score(d) = somme des 1 / (k + rang(d))."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


# --------------------------------------------------------------------------- #
# Fusion des segments voisins
# --------------------------------------------------------------------------- #
def join_overlapping(a: str, b: str, min_overlap: int = 20) -> str:
    """Concatène deux segments consécutifs en retirant la partie répétée.

    La fin de `a` et le début de `b` sont identiques (chevauchement du chunking) :
    on cherche le plus long suffixe de `a` qui est aussi un préfixe de `b`.
    """
    for size in range(min(len(a), len(b)), min_overlap - 1, -1):
        if a.endswith(b[:size]):
            return a + b[size:]
    return a + "\n" + b


def merge_adjacent(chunks: list[Chunk]) -> list[tuple[Chunk, str]]:
    """Regroupe les segments consécutifs d'une même page en passages continus.

    Entrée : segments classés par pertinence. Sortie : (premier segment du
    passage, texte fusionné), dans l'ordre du segment le mieux classé de chaque
    passage. Ex. : [p1_c2, p1_c1, p2_c0] -> [(p1_c1, c1+c2), (p2_c0, c0)].
    """
    groups: list[list[Chunk]] = []
    for chunk in chunks:
        for group in groups:
            same_page = group[0].doc_id == chunk.doc_id and group[0].page == chunk.page
            if same_page and any(abs(c.position - chunk.position) == 1 for c in group):
                group.append(chunk)
                break
        else:
            groups.append([chunk])
    merged = []
    for group in groups:
        group.sort(key=lambda c: c.position)
        text = group[0].text
        for nxt in group[1:]:
            text = join_overlapping(text, nxt.text)
        merged.append((group[0], text))
    return merged


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
class Retriever:
    """Charge une fois les index (Chroma + BM25), puis répond aux recherches."""

    def __init__(self, chunks: list[Chunk] | None = None):
        chunks = chunks or read_chunks()
        self.chunks = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.collection = get_collection()

    def dense(self, question: str, n: int = CANDIDATES, query_vector=None) -> list[tuple[str, float]]:
        from rag.embeddings import embed_query
        from rag.vectorstore import search_by_vector

        vector = embed_query(question) if query_vector is None else query_vector
        return [(r.chunk_id, r.score) for r in search_by_vector(vector, k=n, collection=self.collection)]

    def ranked_ids(self, question: str, method: str = RETRIEVAL_METHOD, query_vector=None) -> list[str]:
        if method == "dense":
            return [cid for cid, _ in self.dense(question, query_vector=query_vector)]
        if method == "bm25":
            return [cid for cid, _ in self.bm25.search(question)]
        if method == "hybrid":
            dense = [cid for cid, _ in self.dense(question, query_vector=query_vector)]
            sparse = [cid for cid, _ in self.bm25.search(question)]
            return [cid for cid, _ in reciprocal_rank_fusion([dense, sparse])]
        raise ValueError(f"méthode inconnue : {method}")

    def retrieve(self, question: str, k: int = TOP_K, method: str = RETRIEVAL_METHOD) -> list[SearchResult]:
        """Les passages les plus pertinents pour la question, avec leurs sources.

        On prend les k meilleurs segments, puis on fusionne les voisins : on
        obtient donc au plus k passages, sans texte en double.
        """
        top = [self.chunks[cid] for cid in self.ranked_ids(question, method)[:k]]
        return [
            SearchResult(chunk_id=first.chunk_id, text=text, title=first.title, url=first.url, page=first.page,
                         score=1.0 / rank)
            for rank, (first, text) in enumerate(merge_adjacent(top), start=1)
        ]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()


def retrieve(question: str, k: int = TOP_K, method: str = RETRIEVAL_METHOD) -> list[SearchResult]:
    return get_retriever().retrieve(question, k=k, method=method)


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Que faire si mes fichiers sont chiffrés par un rançongiciel ?"
    print(f"❓ {question}\n")
    for i, r in enumerate(retrieve(question), start=1):
        print(f"{i}. {r.title} (p.{r.page})\n   « {' '.join(r.text.split())[:160]}… »\n")
