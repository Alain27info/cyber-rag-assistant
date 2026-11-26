from rag.chunking import Chunk
from rag.retrieval import BM25Index, join_overlapping, merge_adjacent, reciprocal_rank_fusion, tokenize


def make_chunk(doc: str, page: int, pos: int, text: str = "x", title: str = "Titre") -> Chunk:
    return Chunk(chunk_id=f"{doc}_p{page}_c{pos}", doc_id=doc, title=title, url="", page=page, position=pos, text=text)


def test_tokenize_lowercases_strips_accents_stopwords_and_plurals():
    assert tokenize("Les Mots de Passe sécurisés") == ["mot", "passe", "securise"]


def test_bm25_finds_exact_rare_term():
    # Au moins 3 documents : avec 2 seulement, la formule IDF de BM25 donne un
    # poids nul à un mot présent dans un document sur deux.
    chunks = [
        make_chunk("a", 1, 0, "Conservez le code IMEI de votre téléphone."),
        make_chunk("b", 1, 0, "Faites des sauvegardes régulières."),
        make_chunk("c", 1, 0, "Appliquez les mises à jour de sécurité."),
        make_chunk("d", 1, 0, "Méfiez-vous des messages inattendus."),
    ]
    assert BM25Index(chunks).search("À quoi sert l'IMEI ?")[0][0] == "a_p1_c0"


def test_rrf_rewards_documents_ranked_well_by_both_methods():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "z", "x"]])
    assert fused[0][0] == "y"  # 2e puis 1er > 1er puis 3e


def test_join_overlapping_removes_repeated_text():
    a = "Première phrase. Phrase répétée par le chevauchement."
    b = "Phrase répétée par le chevauchement. Suite du texte."
    assert join_overlapping(a, b) == "Première phrase. Phrase répétée par le chevauchement. Suite du texte."


def test_join_overlapping_without_overlap_adds_newline():
    assert join_overlapping("Texte A sans rapport.", "Texte B complètement différent.") == (
        "Texte A sans rapport.\nTexte B complètement différent."
    )


def test_merge_adjacent_groups_neighbours_and_keeps_best_rank_order():
    c2 = make_chunk("doc", 1, 2, "bb cc")
    c1 = make_chunk("doc", 1, 1, "aa bb")
    other = make_chunk("doc", 2, 0, "zz")
    merged = merge_adjacent([c2, other, c1])
    assert [first.chunk_id for first, _ in merged] == ["doc_p1_c1", "doc_p2_c0"]
    assert merged[0][1] == "aa bb\nbb cc"  # chevauchement trop court (< 20 car.) : simple saut de ligne


def test_merge_adjacent_keeps_non_adjacent_chunks_separate():
    merged = merge_adjacent([make_chunk("doc", 1, 0), make_chunk("doc", 1, 3)])
    assert len(merged) == 2
