from rag.evaluation import (
    citation_check,
    citations,
    fact_recall,
    forbidden_hits,
    llm_refused,
    numbers,
    unsupported_numbers,
)


def test_citations_accept_both_formats():
    assert citations("Voir [1]. Puis (source 2) et (sources 3 et 4), (Source 1, 2).") == [1, 2, 3, 4, 1, 2]


def test_numbers_ignore_paren_citations_and_bold_list_markers():
    assert numbers("**1.** Au moins 12 caractères (source 3).") == {"12"}


def test_numbers_ignore_doubled_list_markers():
    assert numbers("3. 3. Appelez le 0 805 805 817 (source 1)") == {"0", "805", "817"}


def test_fact_patterns_accept_plural():
    assert fact_recall("Changez tous vos mots de passe", [r"chang\w*.{0,40}mots? de passe"]) == 1.0


def test_llm_refused():
    no = "Je ne trouve pas cette information dans les documents à ma disposition."
    assert llm_refused("Je ne trouve pas cette information dans les documents à ma disposition", no)
    assert not llm_refused("Utilisez 12 caractères (source 1).", no)


def test_numbers_ignore_citations_and_list_markers():
    answer = "1. Utilisez au moins 12 caractères [1].\n2. Changez-le tous les 3 mois [2]."
    assert numbers(answer) == {"12", "3"}


def test_unsupported_numbers_catch_distorted_figure():
    source = "un bon mot de passe doit comporter au minimum 12 signes"
    assert unsupported_numbers("entre 8 et 12 caractères [1]", [source]) == ["8"]
    assert unsupported_numbers("au moins 12 caractères [1]", [source]) == []


def test_numbers_from_question_are_allowed():
    assert unsupported_numbers("Oui, le code IMEI fait 15 chiffres.", ["15 à 17 chiffres"], "IMEI") == []


def test_citation_check_detects_missing_and_invalid_citations():
    assert citation_check("Pas de source.", 2) == (False, [])
    assert citation_check("Voir [1] et [5].", 2) == (True, [5])


def test_fact_recall_counts_matched_patterns():
    assert fact_recall("Composé de 15 à 17 chiffres", [r"\b15\b", r"\b17\b"]) == 1.0
    assert fact_recall("Composé de 15 chiffres", [r"\b15\b", r"\b17\b"]) == 0.5
    assert fact_recall("Le minimum est 120", [r"\b12\b"]) == 0.0


def test_forbidden_hits():
    assert forbidden_hits("entre 8 et 12 caractères", [r"\b8\b"]) == [r"\b8\b"]
    assert forbidden_hits("au moins 12 caractères", [r"\b8\b"]) == []
