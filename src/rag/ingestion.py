"""Étape 1 — Extraction et nettoyage du texte des documents PDF.

Le texte est extrait **page par page** : chaque page devient un enregistrement
qui conserve son document d'origine, son titre et son numéro de page. Ces
métadonnées suivront le texte tout au long du pipeline et permettront à
l'assistant de citer ses sources.

Les fiches de cybermalveillance.gouv.fr sont des plaquettes mises en page
(colonnes, encadrés, texte qui contourne les illustrations). L'extraction brute
contient donc du bruit, traité par les fonctions de nettoyage ci-dessous.

Usage :
    python -m rag.ingestion     # data/raw/*.pdf -> data/processed/pages.jsonl
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

from rag.config import PROCESSED_DIR, RAW_DIR, SOURCES_FILE

PAGES_FILE = PROCESSED_DIR / "pages.jsonl"

# Lignes de « bruit » communes à toutes les fiches : mentions légales, partenaires,
# numéros de version, artefacts graphiques. Elles n'apportent aucune information
# utile pour répondre à une question et pollueraient la recherche.
BOILERPLATE_PATTERNS = [
    r"licence ouverte v?\d\.\d.*",
    r"retrouvez toutes nos publications sur ?:?",
    r"(https?://)?www\.cybermalveillance\.gouv\.fr",
    r"en partenariat avec ?:?",
    r"document réalisé avec nos membres ?:?",
    r"ministère de l['’]intérieur",
    r"agence nationale de la sécurité des systèmes d['’]information",
    r"v\d{6}",           # code de version (ex. V251112)
    r"version \d\.\d",
    r"\d{4,}",           # artefacts numériques isolés (ex. 123456)
]
_BOILERPLATE_RE = re.compile(r"^(?:" + "|".join(BOILERPLATE_PATTERNS) + r")$", re.IGNORECASE)


@dataclass
class Page:
    """Une page de document, unité de base avant le découpage en segments."""

    doc_id: str   # identifiant du document (nom de fichier sans extension)
    source: str   # nom du fichier PDF
    title: str    # titre du document
    url: str      # URL d'origine (traçabilité)
    page: int     # numéro de page, à partir de 1
    text: str     # texte nettoyé


# --------------------------------------------------------------------------- #
# Nettoyage
# --------------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """Nettoyage au niveau des caractères : Unicode, espaces, apostrophes."""
    # NFC : forme canonique unique pour les caractères accentués (é = 1 caractère).
    text = unicodedata.normalize("NFC", text)
    # Apostrophe typographique -> apostrophe droite (« l’attaque » == « l'attaque »).
    text = text.replace("’", "'")
    # Tabulations, espaces insécables et fines -> espace normal.
    text = re.sub(r"[\t   ]", " ", text)
    # Espaces multiples et espaces en bord de ligne.
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def remove_boilerplate(text: str) -> str:
    """Supprime les lignes de bruit (mentions légales, partenaires, artefacts)."""
    return "\n".join(line for line in text.splitlines() if not _BOILERPLATE_RE.match(line.strip()))


def join_broken_lines(text: str) -> str:
    """Recolle les lignes coupées par la mise en page.

    - césure : « les-↵quels » -> « lesquels » ;
    - une ligne suivie d'une ligne commençant par une minuscule est la suite de
      la même phrase : on remplace le saut de ligne par une espace.
    Les titres en majuscules et les débuts de liste restent sur leur propre ligne.
    """
    text = re.sub(r"(\w)-\n([a-zà-ÿ])", r"\1\2", text)
    text = re.sub(r"\n(?=[a-zà-ÿ(«])", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text


def clean_page(text: str) -> str:
    return join_broken_lines(remove_boilerplate(normalize_text(text))).strip()


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def load_sources(path: Path = SOURCES_FILE) -> dict[str, dict[str, str]]:
    """Lit data/sources.csv -> {nom_de_fichier: {titre, url}}."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["fichier"]: row for row in csv.DictReader(f)}


def extract_pdf(path: Path, title: str | None = None, url: str = "") -> list[Page]:
    """Extrait et nettoie le texte d'un PDF, page par page."""
    reader = PdfReader(path)
    meta_title = reader.metadata.title if reader.metadata else None
    title = title or meta_title or path.stem
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_page(page.extract_text() or "")
        if text:  # on ignore les pages vides (ex. : page scannée sans OCR)
            pages.append(Page(doc_id=path.stem, source=path.name, title=title, url=url, page=i, text=text))
    return pages


def load_corpus(raw_dir: Path = RAW_DIR) -> list[Page]:
    """Extrait tous les PDF d'un dossier, enrichis des métadonnées de sources.csv."""
    sources = load_sources()
    pages: list[Page] = []
    for pdf in sorted(raw_dir.glob("*.pdf")):
        info = sources.get(pdf.name, {})
        try:
            pages.extend(extract_pdf(pdf, title=info.get("titre"), url=info.get("url", "")))
        except Exception as exc:  # un PDF corrompu ne doit pas bloquer tout le corpus
            print(f"⚠ échec de l'extraction de {pdf.name} : {exc}")
    return pages


def save_pages(pages: list[Page], path: Path = PAGES_FILE) -> None:
    """Sauvegarde au format JSONL (un objet JSON par ligne)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def read_pages(path: Path = PAGES_FILE) -> list[Page]:
    with path.open(encoding="utf-8") as f:
        return [Page(**json.loads(line)) for line in f]


def main() -> None:
    pages = load_corpus()
    save_pages(pages)
    by_doc = Counter(p.doc_id for p in pages)
    total = sum(len(p.text) for p in pages)
    print(f"{len(by_doc)} documents, {len(pages)} pages, {total} caractères")
    for doc_id, n in by_doc.items():
        chars = sum(len(p.text) for p in pages if p.doc_id == doc_id)
        print(f"  - {doc_id:<36} {n:>2} page(s) {chars:>6} caractères")
    print(f"→ {PAGES_FILE}")


if __name__ == "__main__":
    main()
