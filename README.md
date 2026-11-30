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
| LLM | Qwen2.5-3B quantifié 4 bits via Ollama (llama.cpp) ; Hugging Face Transformers en alternative |
| API | FastAPI |
| Interface | Streamlit |
| Évaluation | jeu de questions de test + métriques de recherche et de réponse |

## 🗺️ Feuille de route

- [x] **Étape 0** — Mise en place du projet (structure, environnement, Git)
- [x] **Étape 1** — Constitution du corpus et extraction du texte des PDF
- [x] **Étape 2** — Découpage des documents en segments (*chunking*)
- [x] **Étape 3** — Création des embeddings
- [x] **Étape 4** — Indexation dans une base vectorielle
- [x] **Étape 5** — Recherche des passages pertinents (*retrieval*)
- [x] **Étape 6** — Génération de réponses avec un LLM
- [x] **Étape 7** — API FastAPI
- [x] **Étape 8** — Interface Streamlit
- [x] **Étape 9** — Évaluation de la pertinence des réponses et des sources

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

## ✂️ Découpage en segments (`src/rag/chunking.py`)

Une page (environ 3 000 caractères) traite de plusieurs sujets. On la découpe en
**segments** plus courts, pour trois raisons :

1. **Précision de la recherche** : le vecteur d'un segment court représente un sujet
   précis, alors que celui d'une page entière est une moyenne floue de plusieurs sujets.
2. **Taille du prompt** : on pourra donner au LLM plusieurs segments pertinents sans le
   noyer sous du texte inutile.
3. **Limite du modèle d'embeddings** : E5 ne lit que 512 tokens et ignore la suite.

Le découpage utilise le `RecursiveCharacterTextSplitter` de LangChain. Il coupe
d'abord aux frontières naturelles : paragraphe, puis ligne, puis phrase, puis mot.
Un **chevauchement** (*overlap*) de 150 caractères répète la fin d'un segment au
début du suivant, pour qu'une idée à cheval sur deux segments ne soit pas perdue.
Chaque segment garde le titre, l'URL et la page de son document.

**Choix de la taille** (`scripts/compare_chunk_sizes.py`) :

| Taille max (car.) | Chevauchement | Segments | Taille médiane | Segments < 200 car. |
|---:|---:|---:|---:|---:|
| 300 | 50 | 396 | 203 | 191 |
| 500 | 100 | 241 | 344 | 58 |
| **800** | **150** | **130** | **666** | **5** |
| 1200 | 200 | 88 | 1021 | 3 |
| 2000 | 300 | 51 | 1765 | 1 |

À 300 caractères, la moitié des segments sont des fragments sans contexte : un titre
isolé (« 4 UTILISEZ UN ANTIVIRUS ») ou une fin de phrase (« ou d'un lien qui vous
attirerait sur un site malveillant. »). Au-delà de 1 200 caractères, un segment mélange
plusieurs conseils. **800 caractères** (environ 200 tokens) est un bon compromis de
départ. Ce choix sera confirmé ou corrigé par l'évaluation de l'étape 9.

## 🔢 Embeddings (`src/rag/embeddings.py`)

Chaque segment est transformé en un **vecteur de 384 nombres** qui représente son sens.
Deux textes de sens proche ont des vecteurs proches, même sans mot commun. La proximité
se mesure par **similarité cosinus**. Les vecteurs sont normalisés (longueur 1) : la
similarité cosinus se réduit alors à un simple produit scalaire.

| Choix | Valeur | Justification |
|---|---|---|
| Modèle | `intfloat/multilingual-e5-small` | multilingue (français), 384 dimensions, assez léger pour un processeur ordinaire |
| Préfixes | `query:` / `passage:` | E5 a été entraîné avec ces préfixes, les omettre dégrade la recherche |
| En-tête contextuel | titre du document + segment | un segment isolé (« CONSERVEZ LES PREUVES… ») ne dit pas de quelle fiche il vient |
| Normalisation | oui | cosinus = produit scalaire, donc calcul rapide |

Le corpus entier (130 segments) est vectorisé en environ 11 secondes sur processeur.

**Observations** (`scripts/demo_embeddings.py`) :

- Une **recherche sémantique** fonctionne déjà : *« J'ai cliqué sur un lien bizarre dans
  un mail »* renvoie en premier la fiche *Hameçonnage*, alors que le mot « hameçonnage »
  n'apparaît pas dans la question.
- Les scores d'E5 sont **tassés** entre 0,75 et 1 : même une recette de tarte obtient
  0,79 face à « mot de passe volé ». Un score isolé n'a donc pas de sens, seul le
  **classement** compte.
- Les embeddings restent sensibles aux mots : *« J'ai oublié mon mot de passe »* (0,965)
  est jugé plus proche de *« Mon mot de passe a été volé »* que *« Mes identifiants ont
  été compromis »* (0,914).
- Il y a un **échec partiel** : *« Mon ordinateur est bloqué et on me demande une
  rançon »* place d'abord la fiche *Faux support technique*, à cause du mot « bloqué »,
  et la fiche *Rançongiciels* n'arrive qu'en 3ᵉ position. C'est une piste d'amélioration
  (re-ranking, recherche hybride), à mesurer à l'étape 9.

## 🗄️ Base vectorielle (`src/rag/vectorstore.py`)

Les vecteurs sont rangés dans **ChromaDB**, avec le texte et les métadonnées de
chaque segment (titre, page, URL). L'index est **persisté sur disque** (`data/index/`) :
on le construit une fois, puis chaque recherche le réutilise sans rien recalculer.

ChromaDB indexe les vecteurs avec **HNSW** (*Hierarchical Navigable Small World*). C'est
un graphe à plusieurs niveaux où chaque vecteur est relié à quelques voisins. La
recherche saute de proche en proche vers la zone de la question au lieu de comparer
tous les vecteurs, comme on passe d'une autoroute à une route puis à une rue. C'est une
recherche **approximative** (ANN) : elle trouve presque toujours les vrais voisins, sans
le garantir.

| Choix | Valeur | Justification |
|---|---|---|
| Distance | cosinus | cohérent avec les vecteurs normalisés de l'étape 3 |
| Fonction d'embedding de Chroma | désactivée | on fournit nos propres vecteurs E5 |
| Reconstruction | suppression puis recréation | idempotente : jamais de doublons |

**Mesures** (`scripts/demo_vectorstore.py`) :

- Sur notre corpus (130 segments), HNSW renvoie **exactement** le même top 4 que la
  recherche exhaustive pour les 5 questions testées.
- Sur 100 000 vecteurs synthétiques regroupés par thèmes :

  | Méthode | Temps par question | Rappel@4 |
  |---|---:|---:|
  | Recherche exhaustive (numpy) | 10,3 ms | 100 % |
  | HNSW (ChromaDB) | 2,2 ms | 98 % |

  HNSW est environ 5 fois plus rapide, pour 2 % de voisins manqués, et l'écart grandit
  avec la taille du corpus. La construction de l'index prend environ 30 s, mais une
  seule fois.
- **Filtrage par métadonnées** : on peut chercher dans un seul document, par exemple
  `where={"doc_id": "cm_piratage_compte"}`.

**Conclusion honnête** : pour 130 segments, une simple recherche numpy suffirait. La base
vectorielle se justifie par la persistance, les métadonnées, le filtrage, et le passage
à l'échelle si le corpus grossit.

## 🔎 Recherche des passages (`src/rag/retrieval.py`)

### Un jeu de test pour mesurer

[`eval/retrieval_questions.jsonl`](eval/retrieval_questions.jsonl) contient
**30 questions** formulées comme un salarié les poserait. Chacune indique la ou les
fiches qui contiennent la réponse. On mesure à quel rang apparaît la première bonne
fiche :

- **Hit@1** : la bonne fiche est classée première ;
- **Hit@4** : la bonne fiche est dans les 4 passages donnés au LLM ;
- **MRR** (*Mean Reciprocal Rank*) : moyenne de 1/rang ; 1 = toujours premier.

### Trois méthodes comparées

| Méthode | Principe | Hit@1 | Hit@4 | MRR |
|---|---|---:|---:|---:|
| **Dense** | similarité des embeddings (sens) | **90 %** | **100 %** | 0,94 |
| BM25 | mots-clés pondérés par leur rareté | 70 % | 93 % | 0,80 |
| Hybride | fusion des rangs dense + BM25 (RRF) | **90 %** | **100 %** | 0,95 |

- **BM25 seul** échoue quand la question n'emploie pas les mots du document :
  *« Quelqu'un s'est connecté à ma messagerie à ma place »* ne contient ni « piratage »
  ni « compte ».
- **L'hybride** corrige 3 erreurs de la recherche dense (SMS bancaire, payer la rançon,
  messagerie piratée), mais en crée 3 autres (ransomwares, double authentification,
  cloud personnel). Le bilan est nul.
- **Décision** : à performance égale, on garde la méthode la plus simple, la recherche
  **dense** (`RETRIEVAL_METHOD` dans `config.py`). L'hybride reste disponible. Avec
  30 questions, un écart d'une ou deux questions n'est pas significatif.
- **Biais possible** : les questions ont été écrites en connaissant le corpus. De vraies
  questions d'utilisateurs seraient plus difficiles.

### Fusion des segments voisins

Dans 21 questions sur 30, le top 4 contient **deux segments consécutifs** d'une même
page, qui partagent jusqu'à 150 caractères à cause du chevauchement. Ils sont
fusionnés en un seul passage continu, sans le texte en double. Le LLM reçoit ainsi
moins de passages, mais plus complets.

## ✍️ Génération (`src/rag/generation.py`)

Le LLM reçoit un **prompt** en trois parties : des consignes (répondre uniquement à
partir des sources, les citer avec [1], [2]…, dire « je ne trouve pas » sinon), les
passages retrouvés numérotés avec leur titre et leur page, puis la question.

| Choix | Valeur | Justification |
|---|---|---|
| Modèle | `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0) | multilingue, affiné pour suivre des consignes, tourne sur processeur |
| Précision | bfloat16 | mesuré 1,9× plus rapide que float32 sur CPU (5,4 contre 2,9 tokens/s) |
| Décodage | glouton (`do_sample=False`) | réponses déterministes, sans « créativité » |
| Longueur | 300 tokens max, 5 points max | un petit modèle qui écrit longtemps finit par inventer |

### Ce qui n'a pas marché du premier coup

**Version 1** (consignes uniquement dans le message système) :

- la réponse sur l'hameçonnage mélangeait des informations des fiches et des conseils
  **inventés**, en 11 points, **sans aucune citation** ;
- sur une question hors sujet (*configurer un routeur Cisco*), le modèle a **inventé
  une procédure complète** au lieu de dire qu'il ne savait pas.

**Version 2** (deux corrections) :

1. **Consignes répétées après la question.** Un petit modèle tient davantage compte de
   ce qu'il a lu en dernier. La réponse devient courte (5 points), chaque point cite sa
   source, et le contenu vient des fiches.
2. **Garde-fou de pertinence.** Si le meilleur passage a un score cosinus inférieur à
   **0,845**, la question est jugée hors du corpus : on répond « je ne trouve pas » **sans
   appeler le LLM**. On n'a pas besoin de compter sur la discipline d'un petit modèle, et
   on économise une minute de calcul.

   | Questions | Score du meilleur passage |
   |---|---|
   | 30 questions du corpus | 0,848 à 0,905 |
   | 8 questions hors corpus (Cisco, BitLocker, congés payés, recette…) | 0,757 à 0,841 |

   ⚠️ La marge entre les deux groupes est **minuscule** (0,007), une conséquence des
   scores tassés d'E5 (étape 3), et le seuil a été calibré sur ces mêmes questions.
   C'est une protection utile mais fragile : une question légitime mal couverte peut
   être refusée.

**Limites de cette première version** : 1 à 2 minutes par réponse sur processeur, et
des reformulations parfois inexactes. Les deux sont traitées dans la section suivante.

### ⚡ Accélération : Ollama et quantification 4 bits

Générer un token oblige à relire tous les paramètres du modèle en mémoire. Sur
processeur, la vitesse est donc limitée par la **bande passante mémoire**, pas par le
calcul (d'où le gain du bfloat16 sur le float32). Deux leviers :

- **la quantification en 4 bits** : 4 fois moins de données à lire qu'en 16 bits, pour
  une perte de qualité généralement faible ;
- **llama.cpp, via Ollama** : des calculs écrits pour les processeurs (AVX2), alors que
  PyTorch émule le bfloat16 sur ce processeur (Ryzen 7 7730U).

Le moteur est interchangeable (`LLM_BACKEND` dans `config.py`). Mesures sur 3 vraies
questions (`scripts/benchmark_llm.py`) :

| Moteur | Taille | Premier mot | Réponse complète |
|---|---:|---:|---:|
| Transformers, Qwen2.5-1.5B, bfloat16 | 3,1 Go | — | ~126 s |
| Ollama, `qwen2.5:1.5b`, 4 bits | 1,0 Go | 5,8 s | **17,6 s** (≈ 7×) |
| Ollama, `qwen2.5:3b`, 4 bits | 1,9 Go | 11,1 s | **22,8 s** (≈ 5,5×) |

Le modèle **3B** est retenu : deux fois plus de paramètres que le 1.5B d'origine, plus
léger sur disque grâce à la quantification, et nettement meilleur (voir l'évaluation).

**Streaming** : la route `POST /ask/stream` envoie d'abord les sources, puis la réponse
morceau par morceau (NDJSON). L'interface affiche les mots au fil de la génération : le
temps total ne change pas, mais l'utilisateur lit la réponse au bout de quelques
secondes.

## 🌐 API REST (`api/main.py`)

L'assistant est exposé par une API **FastAPI**. N'importe quelle application (interface
web, messagerie d'entreprise, script) peut l'interroger en HTTP et recevoir du JSON.

```bash
uvicorn api.main:app --port 8000
```

| Route | Rôle | Durée typique (CPU) |
|---|---|---|
| `GET /health` | état du service, modèles chargés ou non | instantané |
| `POST /search` | passages pertinents seuls, sans LLM | < 1 s |
| `POST /ask` | réponse complète générée et sourcée | ~15 s (Ollama 3B) |
| `POST /ask/stream` | même réponse, envoyée mot par mot (NDJSON) | premiers mots en quelques secondes |
| `GET /docs` | documentation interactive (Swagger), générée automatiquement | — |

Exemple de requête et de réponse pour `POST /ask` :

```json
// requête
{"question": "Que faire si j'ai cliqué sur un lien d'hameçonnage ?", "k": 4}

// réponse
{
  "question": "Que faire si j'ai cliqué sur un lien d'hameçonnage ?",
  "answer": "1. Changez immédiatement votre mot de passe… [1]",
  "refused": false,
  "best_score": 0.879,
  "sources": [{"number": 1, "title": "Fiche réflexe - L'hameçonnage", "page": 1, "url": "https://…", "excerpt": "…"}],
  "retrieval_seconds": 0.1,
  "generation_seconds": 92.2
}
```

**Choix de conception** :

- **Modèles chargés une seule fois au démarrage** (*lifespan*). Charger E5 et Qwen prend
  plusieurs secondes et environ 4 Go de RAM : on ne le refait pas à chaque question.
- **Validation automatique par Pydantic** : une question vide, trop longue (plus de 500
  caractères) ou un `k` hors de l'intervalle 1 à 10 est rejeté avec une erreur **422**
  explicite, avant d'atteindre le pipeline.
- **Routes synchrones et verrou** : FastAPI exécute les routes `def` dans des threads,
  ce qui permet de répondre à `/health` pendant une génération. Un verrou fait passer
  les générations l'une après l'autre, car le LLM occupe déjà tous les cœurs.
- **Tests sans modèle** : `tests/test_api.py` remplace le pipeline par de fausses
  fonctions et vérifie le contrat de l'API (routes, validation, format JSON) en
  quelques millisecondes.

Un client d'exemple est fourni : `python scripts/api_client.py "ma question"`.

## 💬 Interface (`app/streamlit_app.py`)

Une interface de discussion **Streamlit** qui appelle l'API. Elle ne contient aucune
logique RAG : le moteur (API) et l'interface sont séparés, ce qui permet de les faire
évoluer, de les tester et de les déployer indépendamment.

![Interface CyberRAG](docs/interface.jpg)

*Capture réelle, laissée telle quelle : la réponse affirme « entre 8 et 12 caractères »
alors que la source [1] indique « au minimum 12 ». Le LLM avait la bonne information
sous les yeux et l'a déformée. Ce type d'erreur de fidélité est mesuré à l'étape 9.*

- **Les sources d'abord, puis la réponse mot par mot.** L'interface appelle
  `/ask/stream` : les fiches trouvées s'affichent en moins d'une seconde, puis la
  réponse s'écrit au fil de la génération. L'utilisateur sait tout de suite sur quoi la
  réponse va s'appuyer, et voit ce qui se passe (« le modèle lit les sources… »).
- **Des sources vérifiables.** Chaque source est un lien vers le PDF officiel, ouvert
  directement à la bonne page (`…pdf#page=2`).
- **Un refus explicite.** Une question hors du corpus est affichée comme telle, pas
  comme une réponse.
- **L'état de l'API** est indiqué dans la barre latérale, et les erreurs sont traduites
  en messages lisibles (API injoignable, question invalide).
- **Sécurité** : Streamlit écoute par défaut sur toutes les interfaces réseau.
  `.streamlit/config.toml` le limite à `localhost`, l'interface n'est donc pas exposée
  au réseau.

```bash
uvicorn api.main:app --port 8000      # terminal 1 : l'API
streamlit run app/streamlit_app.py    # terminal 2 : l'interface -> http://localhost:8501
```

Les tests (`tests/test_app.py`) utilisent `AppTest` de Streamlit : le script est exécuté
sans navigateur, avec une API simulée.

## 📁 Structure du dépôt

```
.
├── api/
│   └── main.py           # API FastAPI : /health, /search, /ask
├── app/
│   ├── streamlit_app.py  # interface de discussion
│   └── api_client.py     # appels à l'API depuis l'interface
├── docs/                 # captures d'écran
├── data/
│   ├── sources.csv       # liste des documents du corpus (titre, URL)
│   ├── raw/              # PDF du corpus
│   └── processed/        # textes extraits et segments (générés)
├── eval/
│   ├── retrieval_questions.jsonl  # 30 questions de test (fiches attendues)
│   ├── evaluate_retrieval.py      # recherche : Hit@1, Hit@4, MRR par méthode
│   ├── guard_questions.jsonl      # 24 questions jamais vues (garde-fou)
│   ├── evaluate_guard.py          # garde-fou : acceptées / refusées
│   ├── answer_questions.jsonl     # 14 questions à fait vérifiable
│   ├── evaluate_answers.py        # réponses : faits, fidélité, citations, refus
│   └── results/                   # réponses et métriques par moteur et prompt
├── notebooks/            # explorations
├── scripts/
│   ├── download_corpus.py
│   ├── compare_chunk_sizes.py
│   ├── demo_embeddings.py
│   ├── demo_vectorstore.py
│   ├── demo_generation.py
│   ├── benchmark_llm.py  # vitesse des moteurs de génération
│   └── api_client.py     # exemple de client de l'API
├── src/rag/              # cœur du pipeline RAG
│   ├── config.py         # paramètres centralisés
│   ├── ingestion.py      # extraction et nettoyage des PDF
│   ├── chunking.py       # découpage en segments
│   ├── embeddings.py     # vectorisation (E5)
│   ├── vectorstore.py    # index ChromaDB
│   ├── retrieval.py      # recherche dense / BM25 / hybride
│   ├── generation.py     # prompt, garde-fou, moteurs LLM, streaming
│   └── evaluation.py     # métriques d'évaluation des réponses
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

# LLM local : installer Ollama (https://ollama.com), puis
ollama pull qwen2.5:3b
```

## ▶️ Utilisation

```bash
python scripts/download_corpus.py   # télécharge les PDF listés dans data/sources.csv
python -m rag.ingestion             # extrait le texte -> data/processed/pages.jsonl
python -m rag.chunking              # découpe en segments -> data/processed/chunks.jsonl
python -m rag.embeddings            # vectorise les segments -> data/processed/embeddings.npy
python -m rag.vectorstore           # construit l'index ChromaDB -> data/index/
python scripts/demo_embeddings.py   # démo : similarités et mini-recherche
python scripts/demo_vectorstore.py  # démo : persistance, exactitude, passage à l'échelle
python eval/evaluate_retrieval.py   # compare les méthodes de recherche
python -m rag.retrieval "ma question"   # teste une recherche
python -m rag.generation "ma question"  # pose une question à l'assistant
python scripts/demo_generation.py   # démo : sans RAG vs avec RAG, hors sujet
python scripts/benchmark_llm.py      # compare la vitesse des moteurs de génération
python eval/evaluate_guard.py       # évalue le garde-fou sur des questions jamais vues
python eval/evaluate_answers.py     # évalue les réponses (faits, fidélité, citations)
uvicorn api.main:app --port 8000    # lance l'API (documentation : http://localhost:8000/docs)
streamlit run app/streamlit_app.py  # lance l'interface (http://localhost:8501), API requise
pytest                              # lance les tests
```

## 📊 Évaluation (`eval/`)

### Méthode

Chaque maillon est évalué séparément, sur des jeux de questions écrits à la main :

| Ce qu'on mesure | Jeu de test | Script |
|---|---|---|
| Recherche : la bonne fiche est-elle retrouvée ? | 30 questions | `evaluate_retrieval.py` |
| Garde-fou : refuse-t-il le hors-sujet, et seulement lui ? | 24 questions **jamais vues** | `evaluate_guard.py` |
| Réponses : exactes, fidèles aux sources, sourcées ? | 14 questions à fait vérifiable | `evaluate_answers.py` |

Les métriques de réponse sont **automatiques, déterministes et explicables**, sans
« LLM juge » (un petit modèle juge mal, un grand modèle par API est payant) :

- **faits clés** : la réponse contient-elle le fait attendu ? (« 12 » caractères,
  « 0 805 805 817 », « \*#06# »…, exprimés par des expressions régulières) ;
- **fidélité numérique** : chaque nombre de la réponse figure-t-il dans les sources ?
  Un nombre absent a été inventé ou déformé ;
- **erreurs connues** : par exemple « 8 » caractères pour un mot de passe ;
- **citations** : présentes, et renvoyant à des sources qui existent ;
- **refus à tort**, par le garde-fou ou par le LLM lui-même.

### Résultats des réponses (14 questions)

| Métrique | Transformers 1.5B, v2 | Ollama 3B, v2 | Ollama 3B, v3 | Ollama 3B, v4 | **Ollama 3B, v4 rapide** |
|---|---:|---:|---:|---:|---:|
| Segments (k) / réponse max | 4 / 300 tok. | 4 / 300 | 4 / 300 | 4 / 300 | **3 / 200** |
| Bonne fiche parmi les sources | 100 % | 100 % | 100 % | 100 % | **100 %** |
| Faits clés présents | 61 % | 64 % | 75 % | 75 % | **71 %** |
| Réponses complètes | 57 % | 64 % | 71 % | 71 % | **71 %** |
| Nombre absent des sources | 14 % | 0 % | 0 % | 0 % | **0 %** |
| Erreur connue (« 8 caractères ») | 7 % | 0 % | 0 % | 0 % | **0 %** |
| Au moins une citation | 71 % | 86 % | 100 % | 100 % | **100 %** |
| Citation vers une source inexistante | 14 % | 29 % | 0 % | 0 % | **0 %** |
| Refus à tort par le LLM | 0 % | 21 % | 7 %¹ | 0 % | **0 %** |
| Temps du LLM (lecture + écriture) | 126 s | 27 s | 32 s | 22 s | **14 s** |

¹ Réponse incohérente plutôt que refus : elle commence par « je ne trouve pas », puis
répond correctement.

*Les métriques ont été corrigées en cours de route, puis recalculées pour toutes les
configurations avec la même grille (`--rescore`) : la numérotation doublée par le
modèle (« 3. 3. … ») était comptée comme un chiffre inventé, et un fait attendu exigeait
« mot de passe » au singulier alors que « changez vos mots de passe » est juste.*

**Ce que montrent ces chiffres** :

- **La recherche n'est jamais en cause** (100 %) : les pertes d'information viennent
  toutes de la génération.
- **Un prompt est réglé pour un modèle donné.** Avec le prompt v2, le 3B confondait les
  citations `[n]` avec la numérotation de sa liste et refusait 21 % des questions par
  excès de prudence. Le prompt v3 (citations « (source n) », refus réservé au cas où
  aucune source ne parle du sujet, réponse directe en premier) corrige ces deux défauts.
- Le **prompt v4** ne demande une réponse courte (« 12 », « Non ») que si la question
  en attend une : v3 commençait par « 1. Non » sur des questions ouvertes.
- **Réglage retenu, « v4 rapide »** : 3 segments et des réponses de 4 points au plus.
  Le temps du LLM baisse d'environ 35 % (22 s → 14 s) pour une perte d'environ une
  demi-question sur 14 en faits clés, un écart faible au vu de la taille du jeu de test.
  L'écriture représente la majeure partie du temps : raccourcir les réponses est le
  levier le plus efficace. Les réglages restent modifiables dans `config.py`.
- **Bilan** : environ 9 fois plus rapide qu'au départ (126 s → 14 s), faits clés de
  61 % à 71 %, plus de chiffre déformé ni de citation invalide.

### Garde-fou sur 24 questions jamais vues

|  | Acceptée | Refusée |
|---|---:|---:|
| Couverte par le corpus (12) | 12 | 0 |
| Hors corpus (12) | 4 | 8 |

Aucune question légitime n'est refusée, mais 4 questions hors sujet sur 12 passent
(« attaque DDoS », « impôts en ligne », « forfait mobile », « VPN »). Le seuil semblait
parfait sur les questions qui avaient servi à le fixer : c'est du **surapprentissage**.
Il n'a volontairement pas été réajusté sur ces nouvelles questions.

### Limites restantes

- Des conseils encore **omis** malgré une source correcte : « débranchez le disque de
  sauvegarde », « n'appelez pas le numéro » (faux support technique).
- Des passages **inventés ou incohérents**, rares mais présents.
- Des jeux de test **petits** (14 à 30 questions), écrits en connaissant le corpus : de
  vraies questions d'utilisateurs seraient plus difficiles.
- Pistes : un modèle plus grand ou une API, un re-ranking des passages, un « LLM juge »
  (RAGAS) avec un modèle plus puissant, de vraies questions d'utilisateurs.

## ⚠️ Avertissement

Projet pédagogique. Les réponses de l'assistant ne remplacent pas les conseils officiels :
en cas d'incident, rendez-vous sur [cybermalveillance.gouv.fr](https://www.cybermalveillance.gouv.fr).
