"""Télécharge les PDF du corpus listés dans data/sources.csv vers data/raw/.

Usage :
    python scripts/download_corpus.py
"""

import csv
import time
import urllib.request
from pathlib import Path

import truststore

# Vérifie les certificats HTTPS avec le magasin du système (Windows, macOS, Linux)
# plutôt qu'avec celui embarqué par Python, souvent incomplet sous Windows.
truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (compatible; cyberrag-corpus/0.1)"


def fetch(url: str, retries: int = 3) -> bytes:
    """Télécharge une URL, avec nouvelles tentatives en cas d'erreur réseau."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except (TimeoutError, OSError) as exc:
            if attempt == retries:
                raise
            print(f"  tentative {attempt} échouée ({exc}), nouvel essai…")
            time.sleep(5 * attempt)
    raise RuntimeError("inaccessible")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with SOURCES.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        out = RAW_DIR / row["fichier"]
        if out.exists():
            print(f"= {out.name} (déjà présent)")
            continue
        data = fetch(row["url"])
        if not data.startswith(b"%PDF"):
            raise ValueError(f"{row['url']} ne renvoie pas un PDF")
        out.write_bytes(data)
        print(f"✓ {out.name} ({len(data) // 1024} Ko)")
        time.sleep(1)  # pause entre deux téléchargements, par politesse envers le serveur
    print(f"{len(rows)} documents dans {RAW_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
