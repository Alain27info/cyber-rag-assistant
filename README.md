# 🛡️ CyberRAG — Assistant documentaire de cybersécurité (RAG + LLM)

Assistant de question-réponse qui aide les salariés d'une entreprise à adopter les bons
réflexes de cybersécurité : mots de passe, hameçonnage, sauvegardes, rançongiciels…
Il répond **à partir de documents officiels** et **cite ses sources**.

> Projet personnel d'apprentissage de l'IA générative : architecture RAG
> (*Retrieval-Augmented Generation*) construite de bout en bout, de l'ingestion des PDF
> jusqu'à l'évaluation de la qualité des réponses.

---

## 🧭 Principe du RAG

Un LLM seul ne connaît pas vos documents et peut « halluciner ». Le RAG lui fournit,
au moment de la question, les passages pertinents du corpus :

```
            ┌──────────── INDEXATION (hors ligne) ────────────┐
 PDF ──► extraction ──► chunking ──► embeddings ──► base vectorielle
                                                         │
            ┌──────────── INTERROGATION (en ligne) ──────┼────┐
 Question ──► embedding ──► recherche top-k ◄────────────┘    │
                                  │                            │
                                  ▼                            │
                 prompt (question + passages) ──► LLM ──► réponse + sources
```

## 🛠️ Stack technique

| Brique | Outil |
|---|---|
| Langage | Python 3.12 |
| Extraction PDF | `pypdf` |
| Orchestration | LangChain |
| Embeddings | Hugging Face (`sentence-transformers`, modèle multilingue E5) |
| Base vectorielle | ChromaDB (ou FAISS) |
| LLM | Hugging Face Transformers (modèle *instruct* léger) |
| API | FastAPI |
| Interface | Streamlit |
| Évaluation | jeu de questions de test + métriques de recherche et de réponse |

## 🗺️ Feuille de route

- [x] **Étape 0** — Mise en place du projet (structure, environnement, Git)
- [x] **Étape 1** — Constitution du corpus et extraction du texte des PDF
- [ ] **Étape 2** — Découpage des documents en segments (*chunking*)
- [ ] **Étape 3** — Création des embeddings
- [ ] **Étape 4** — Indexation dans une base vectorielle
- [ ] **Étape 5** — Recherche des passages pertinents (*retrieval*)
- [ ] **Étape 6** — Génération de réponses avec un LLM
- [ ] **Étape 7** — API FastAPI
- [ ] **Étape 8** — Interface Streamlit
- [ ] **Étape 9** — Évaluation de la pertinence des réponses et des sources

## 📚 Corpus

Fiches pratiques et fiches réflexes publiées par
[cybermalveillance.gouv.fr](https://www.cybermalveillance.gouv.fr) (dispositif national
d'assistance aux victimes de cybermalveillance). La liste complète, avec les URL
d'origine, est dans [`data/sources.csv`](data/sources.csv).

**Licence** : ces contenus sont publiés sous
[Licence Ouverte / Open Licence Etalab 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
Source : cybermalveillance.gouv.fr. Ce projet n'est pas affilié à cybermalveillance.gouv.fr.

**Volume** : 11 documents, 24 pages, environ 73 000 caractères après nettoyage.

### Extraction et nettoyage (`src/rag/ingestion.py`)

Le texte est extrait **page par page** avec `pypdf`. Chaque page garde ses métadonnées
(document, titre, URL d'origine, numéro de page) pour que l'assistant puisse citer ses
sources. Les fiches sont des plaquettes mises en page : texte en colonnes, encadrés,
texte qui contourne les illustrations. L'extraction brute est donc bruitée, et le
nettoyage se fait en trois passes :

| Problème observé | Traitement |
|---|---|
| Mentions légales et partenaires répétés dans **chaque** fiche | suppression des lignes qui correspondent à une liste de motifs explicites |
| Artefacts graphiques (« 123456 » isolé, codes de version) | suppression de la ligne, mais seulement si elle ne contient rien d'autre |
| Phrases hachées par la mise en page, césures (« les-↵quels ») | recollage : une ligne qui commence par une minuscule prolonge la précédente |
| Absence de titre dans les métadonnées des PDF | titres lus dans `data/sources.csv` |

**Limite connue** : certains mots restent coupés par des espaces issues de la
justification du texte (« combi nai sons »). Le cas est rare et a peu d'effet sur la
recherche sémantique.

Le résultat est enregistré dans `data/processed/pages.jsonl`, avec un objet JSON par page.

## 📁 Structure du dépôt

```
.
├── api/                  # API FastAPI
├── app/                  # Interface Streamlit
├── data/
│   ├── sources.csv       # liste des documents du corpus (titre, URL)
│   ├── raw/              # PDF du corpus
│   └── processed/        # textes extraits et segments (générés)
├── eval/                 # jeu de questions de test et scripts d'évaluation
├── notebooks/            # explorations
├── scripts/
│   └── download_corpus.py
├── src/rag/              # cœur du pipeline RAG
│   ├── config.py         # paramètres centralisés
│   └── ingestion.py      # extraction et nettoyage des PDF
└── tests/                # tests unitaires (pytest)
```

## 🚀 Installation

```bash
git clone https://github.com/Alain27info/cyber-rag-assistant.git
cd cyber-rag-assistant
py -3.12 -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements-dev.txt
pip install -e .
```

## ▶️ Utilisation

```bash
python scripts/download_corpus.py   # télécharge les PDF listés dans data/sources.csv
python -m rag.ingestion             # extrait le texte -> data/processed/pages.jsonl
pytest                              # lance les tests
```

## 📊 Résultats

*À compléter à l'étape 9.*

## ⚠️ Avertissement

Projet pédagogique. Les réponses de l'assistant ne remplacent pas les conseils officiels :
en cas d'incident, rendez-vous sur [cybermalveillance.gouv.fr](https://www.cybermalveillance.gouv.fr).
