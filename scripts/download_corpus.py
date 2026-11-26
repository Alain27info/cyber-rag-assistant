"""Télécharge les PDF du corpus listés dans data/sources.csv vers data/raw/.

Usage :
    python scripts/download_corpus.py
"""

import csv
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (compatible; cyberrag-corpus/0.1)"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with SOURCES.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        out = RAW_DIR / row["fichier"]
        if out.exists():
            print(f"= {out.name} (déjà présent)")
            continue
        req = urllib.request.Request(row["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            raise ValueError(f"{row['url']} ne renvoie pas un PDF")
        out.write_bytes(data)
        print(f"✓ {out.name} ({len(data) // 1024} Ko)")
    print(f"{len(rows)} documents dans {RAW_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
