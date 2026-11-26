from rag.config import RAW_DIR
from rag.ingestion import (
    extract_pdf,
    join_broken_lines,
    load_sources,
    normalize_text,
    remove_boilerplate,
)


def test_normalize_spaces_tabs_and_apostrophes():
    assert normalize_text("•\tl’attaque   ici  \n  suite") == "• l'attaque ici\nsuite"


def test_remove_boilerplate_drops_legal_lines_and_artifacts():
    text = "Licence Ouverte v2.0 (ETALAB)\nVrai contenu\n123456\nV251112\nwww.cybermalveillance.gouv.fr"
    assert remove_boilerplate(text) == "Vrai contenu"


def test_remove_boilerplate_keeps_sentences_mentioning_the_site():
    text = "Signalez-le sur www.cybermalveillance.gouv.fr pour être aidé."
    assert remove_boilerplate(text) == text


def test_join_broken_lines_repairs_hyphenation_and_wrapping():
    assert join_broken_lines("les-\nquels sont\nvulnérables") == "lesquels sont vulnérables"


def test_join_broken_lines_keeps_headings_separate():
    assert join_broken_lines("fin de phrase.\nUTILISEZ UN MOT DE PASSE") == "fin de phrase.\nUTILISEZ UN MOT DE PASSE"


def test_extract_real_pdf():
    info = load_sources()["cm_mots_de_passe.pdf"]
    pages = extract_pdf(RAW_DIR / "cm_mots_de_passe.pdf", title=info["titre"], url=info["url"])
    full = " ".join(p.text for p in pages)
    assert [p.page for p in pages] == [1, 2]
    assert pages[0].title == "Fiche pratique - Les mots de passe"
    assert "12 signes" in full
    lines = [line for p in pages for line in p.text.splitlines()]
    assert "Licence Ouverte" not in full
    # L'artefact isolé « 123456 » disparaît, mais l'exemple cité dans le texte reste.
    assert "123456" not in lines
    assert "comme 123456, azerty" in full
