"""Compare l'effet de la taille des segments sur le découpage du corpus.

Usage :
    python scripts/compare_chunk_sizes.py
"""

from rag.chunking import chunk_pages
from rag.ingestion import read_pages

# Une phrase-clé du corpus : un « bon » découpage la garde entière dans un segment.
KEY_FACT = "un bon mot de passe doit comporter au minimum 12 signes"

pages = read_pages()
print(f"{'taille':>6} {'overlap':>7} {'segments':>8} {'médiane':>7} {'< 200 car.':>10} {'fait-clé entier':>15}")
for size, overlap in [(300, 50), (500, 100), (800, 150), (1200, 200), (2000, 300)]:
    chunks = chunk_pages(pages, size, overlap)
    sizes = sorted(len(c.text) for c in chunks)
    tiny = sum(s < 200 for s in sizes)
    intact = any(KEY_FACT in " ".join(c.text.split()) for c in chunks)
    print(f"{size:>6} {overlap:>7} {len(chunks):>8} {sizes[len(sizes) // 2]:>7} {tiny:>10} {'oui' if intact else 'NON':>15}")
