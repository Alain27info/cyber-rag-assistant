from rag.chunking import chunk_pages
from rag.ingestion import Page


def make_page(text: str, page: int = 1) -> Page:
    return Page(doc_id="doc", source="doc.pdf", title="Titre", url="https://exemple.fr", page=page, text=text)


LONG_TEXT = "\n".join(f"Phrase numéro {i} qui parle de sécurité informatique." for i in range(60))


def test_chunks_respect_max_size():
    chunks = chunk_pages([make_page(LONG_TEXT)], chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = chunk_pages([make_page(LONG_TEXT)], chunk_size=200, chunk_overlap=60)
    last_line_of_first = chunks[0].text.splitlines()[-1]
    assert chunks[1].text.startswith(last_line_of_first)


def test_short_page_gives_single_chunk():
    chunks = chunk_pages([make_page("Texte court.")], chunk_size=200, chunk_overlap=40)
    assert [c.text for c in chunks] == ["Texte court."]


def test_metadata_is_copied_and_ids_are_unique():
    chunks = chunk_pages([make_page(LONG_TEXT, 1), make_page(LONG_TEXT, 2)], chunk_size=200, chunk_overlap=40)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.title == "Titre" and c.url == "https://exemple.fr" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].chunk_id == "doc_p1_c0"


def test_sentences_are_not_cut_when_possible():
    chunks = chunk_pages([make_page(LONG_TEXT)], chunk_size=200, chunk_overlap=40)
    assert all(c.text.endswith(".") for c in chunks)
