# Guide d'installation (local et Docker Compose)

## 1. Prérequis

- Python 3.11 et [uv](https://docs.astral.sh/uv/) (ou pip).
- [Ollama](https://ollama.com) avec les modèles à poids ouverts :

```bash
ollama pull qwen2.5:7b        # LLM texte (réponses structurées)
ollama pull qwen2.5vl:7b      # VLM Qwen2.5-VL-7B-Instruct (photographies)
```

- Modèles Hugging Face (mis en cache au premier téléchargement) : `clip-ViT-B-32`, `clip-ViT-B-32-multilingual-v1`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- Docker Desktop (optionnel, pour Docker Compose).

## 2. Installation locale

```bash
git clone <dépôt> && cd MDox
cp .env.example .env     # renseigner les jetons et le secret d'approbation
uv sync                  # ou : pip install -e . && pip install pytest
```

Variables `.env` importantes (voir `.env.example`) :

| Variable | Rôle |
| --- | --- |
| `OLLAMA_BASE_URL` | URL du service Ollama (défaut `http://127.0.0.1:11434`) |
| `MAINTIDOC_LLM_MODEL`, `MAINTIDOC_VLM_MODEL` | Modèles texte et vision |
| `MAINTIDOC_LLM_MODE` | `auto` (Ollama si joignable, sinon repli extractif), `ollama` ou `offline` |
| `MAINTIDOC_APPROVAL_SECRET` | Secret HMAC de signature des jetons d'approbation (à changer en production) |
| `MAINTIDOC_TOKEN_*` | Jetons d'API des identités de démonstration (hachés dans `data/identities.json`) |
| `MAINTIDOC_BOT_TOKEN` | Jeton partagé bot ↔ API |
| `TELEGRAM_BOT_TOKEN` | Jeton du bot Telegram (BotFather), uniquement pour le bot |
| `POSTGRES_*` | Base optionnelle pour l'étape 1 (pgvector) |

Ne jamais committer `.env` ni les jetons réels.

## 3. Préparation des données et des modèles

```bash
python scripts/setup_data.py
```

Cette commande copie le dossier `Nouveau dossier (3)/Datas et les pdfs pour le fine tuning` vers ses emplacements exacts :

- PDF → `data/pdfs/fine_tuning_sources/` (33 fichiers) ;
- datasets, manifestes et images → `data/datasets/fine_tuning/` (9 fichiers + 138 images) ;
- `manifest.csv` → `data/documents/manifest.csv`.

Puis :

```bash
python scripts/build_index.py             # index multimodal (passages texte + figures CLIP)
python scripts/build_reranker_dataset.py  # 1 013 triplets vérifiés, séparés par document
python scripts/train_reranker.py          # reranker adapté versionné (CPU, ~5 min)
python scripts/evaluate_reranker.py       # rapport comparatif nDCG@5 / MRR@10
```

## 4. Lancer les services

```bash
streamlit run app.py                       # interface V2 : http://localhost:8501
uvicorn api.main:app --port 8000           # API : http://localhost:8000/docs
python -m bot.telegram_bot                 # bot Telegram (si TELEGRAM_BOT_TOKEN est défini)
```

## 5. Docker Compose

Le fichier `docker-compose.yml` décrit la pile complète :

| Service | Image / build | Port(s) hôte | Rôle |
| --- | --- | --- | --- |
| `postgres` | `pgvector/pgvector:pg16` | 5432 | métadonnées / étape 1 pgvector |
| `qdrant` | `qdrant/qdrant:latest` | 6333, 6334 | base vectorielle (architecture cible) |
| `minio` | `bitnamilegacy/minio:latest` | 9000, 9001 | stockage de fichiers compatible S3 |
| `mlflow` | `ghcr.io/mlflow/mlflow:latest` | 5000 | suivi des expériences (`maintidoc-evaluation`, `maintidoc-reranker`) |
| `api` | build local | 8000 | FastAPI : identités, workflow, MCP |
| `streamlit` | build local | 8502 → 8501 | interface V2 (port 8502 si 8501 est occupé) |
| `bot` (profil `bot`) | build local | — | bot Telegram relié à l'API |

```bash
docker compose up -d --build                  # api + streamlit + postgres + qdrant + minio + mlflow
docker compose --profile bot up -d --build    # ajoute le bot Telegram
docker compose ps
docker compose logs -f api
```

Variables de ports : `API_PORT` (défaut 8000), `STREAMLIT_PORT` (défaut 8502), `MLFLOW_PORT` (5000), `QDRANT_HTTP_PORT` (6333), `MINIO_PORT` (9000). Le cache Hugging Face de l'hôte `~/.cache/huggingface` est monté dans les conteneurs (`HF_CACHE_DIR` pour le changer).

Remarques :

- L'image applicative installe **torch CPU uniquement** (pas de paquets CUDA) pour rester légère.
- MinIO utilise l'image `bitnamilegacy/minio:latest` (l'image Docker Hub `minio/minio` n'est plus accessible publiquement).
- MLflow démarre avec un seul worker (`--workers 1`) pour limiter la mémoire.
- Docker Desktop doit disposer d'au moins **6 à 8 Go de RAM** pour lancer toute la pile (infrastructure + API + Streamlit). Avec 2 Go, les conteneurs lourds peuvent être arrêtés par le système (code 137) ; arrêtez les services inutiles ou augmentez la mémoire dans Docker Desktop → Settings → Resources.

Pour enregistrer une évaluation dans MLflow : `docker compose up -d mlflow`, puis `MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/evaluate_reranker.py` (ou `evaluate_system.py`, déjà configuré dans `.env`).

Remarques :

- L'index, les figures, les modèles et les rapports sont montés depuis l'hôte (`./data`, `./models`, `./prompts`, `./reports`). Exécutez d'abord `setup_data.py`, `build_index.py` et l'entraînement du reranker sur l'hôte (ou dans le conteneur).
- Ollama s'exécute sur l'hôte ; `OLLAMA_BASE_URL` pointe par défaut sur `http://host.docker.internal:11434`.
- Le serveur MCP est lancé en sous-processus stdio par l'API / Streamlit ; il n'a pas de port exposé.

## 6. Vérification

```bash
python -m pytest tests -q
python scripts/evaluate_system.py
python scripts/demo_e2e.py --offline
```

## 7. Comptes de démonstration

| Identité | Rôle | Sites | Télégramme lié |
| --- | --- | --- | --- |
| `tech.casa` | technicien | CASA | `1001` |
| `tech.rabat` | technicien | RABAT | `1002` |
| `chef.equipe` | chef d'équipe | CASA, RABAT | `1003` |
| `lecteur` | lecture seule | aucun | non lié |

Les jetons d'API sont dans `.env` ; `data/identities.json` ne contient que leurs hachages SHA-256 et la liaison Telegram.
