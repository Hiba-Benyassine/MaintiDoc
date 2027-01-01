# MAINTiDOC V2 — Assistant documentaire multimodal et agentique

MAINTiDOC est un assistant pour techniens de maintenance. Il répond à des questions à partir de manuels PDF, schémas et photographies, avec des citations vérifiables. Il consulte l'historique des interventions via MCP et prépare des tickets de maintenance. Un ticket n'est créé qu'après une approbation humaine explicite du contenu exact.

Ce dépôt couvre les **étapes 2, 3 et 4** de la feuille de route (l'étape 1 est le notebook `Partie1_RAG_Multimodal.ipynb`).

## Démarrage rapide (local)

Prérequis : Python 3.11, Ollama avec les modèles `qwen2.5:7b` et `qwen2.5vl:7b` (poids ouverts), modèles CLIP et cross-encoder en cache Hugging Face (`clip-ViT-B-32`, `clip-ViT-B-32-multilingual-v1`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).

```bash
cp .env.example .env                # renseigner les jetons et le secret d'approbation
python scripts/setup_data.py        # place le corpus dans data/pdfs/fine_tuning_sources et data/datasets/fine_tuning
python scripts/build_index.py       # index multimodal : 10 740 passages + 1 063 figures CLIP
python scripts/build_reranker_dataset.py   # 1 013 triplets vérifiés (séparés par document)
python scripts/train_reranker.py    # entraîne le reranker adapté (models/reranker/current)
python scripts/evaluate_reranker.py # rapport nDCG@5 / MRR@10
streamlit run app.py                # interface V2 : texte, photo, MCP, ticket, système
```

Services HTTP et bot :

```bash
uvicorn api.main:app --port 8000                 # API FastAPI (identités, workflow, MCP)
python -m bot.telegram_bot                       # bot Telegram (TELEGRAM_BOT_TOKEN requis)
python scripts/demo_e2e.py --offline             # démonstration de bout en bout
python -m pytest tests -q                        # 43 tests (sécurité, MCP, workflow, API, reranker)
python scripts/evaluate_system.py                # rapport d'évaluation (~150 scénarios)
```

## Architecture

```
Clients : Streamlit V2 | Bot Telegram | API FastAPI
            |
         FastAPI : authentification (jetons d'API, identité Telegram liée), rôles, sessions
            |
         LangGraph : verify_access -> analyze_request (VLM) -> retrieve (texte + figures CLIP,
                     fusion RRF, reranking) -> consult_mcp -> build_answer -> evidence_check
                     -> prepare_ticket -> [INTERRUPTION approbation humaine] -> create_ticket -> finalize
            |
   RAG multimodal            VLM Qwen2.5-VL-7B        Serveur MCP maintenance
   BM25 + CLIP + reranker    (Ollama, poids ouverts)  get_equipment_history / get_open_tickets
                                                      create_ticket (jeton signé, idempotence)
            |
   Données : index local (passages + figures), PostgreSQL pgvector (étape 1), MLflow/Docker Compose
```

Points clés :

- **Recherche texte** : BM25 sur 10 740 passages (PDF + fiches internes + extraits vérifiés du corpus).
- **Recherche texte-image** : CLIP `clip-ViT-B-32-multilingual-v1` (requêtes FR) aligné avec `clip-ViT-B-32` (1 063 figures).
- **Fusion** : Reciprocal Rank Fusion (RRF), poids plus fort pour les figures quand la demande contient une image.
- **Reranker** : `none` (ordre de fusion), `initial` (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), `adapted` (`models/reranker/current`, version `maintidoc-reranker-v1`).
- **VLM** : Qwen2.5-VL-7B-Instruct via Ollama (`qwen2.5vl:7b`), sortie structurée Pydantic.
- **Sorties** : `AnswerResponse` Pydantic (`status`, `answer`, `citations`, `uncertainties`, `clarification_question`, `proposed_action`, `metadata` avec versions modèle/prompt/reranker/index et budgets).
- **Sécurité** : filtrage documentaire avant récupération (droits `technicien` / `chef_equipe`), contrôle d'accès par site côté serveur MCP, jeton d'approbation HMAC lié à l'utilisateur et au contenu exact, usage unique, expiration 15 min, idempotence par brouillon, détection d'injection de prompt.
- **Budgets** : 3 appels MCP max, 6 appels modèle max, 60 s de traitement automatique, image ≤ 5 Mo.

## Livrables et emplacements

| Réf. | Livrable | Emplacement |
| --- | --- | --- |
| L2.1 | Module d'analyse d'images avec VLM | `maintidoc/vision.py`, `prompts/visual_analysis_v1.yaml` |
| L2.2 | Pipeline RAG multimodal | `maintidoc/retrieval.py`, `maintidoc/store.py`, `scripts/build_index.py` |
| L2.3 | Jeu de données d'adaptation (1 013 exemples vérifiés) | `data/datasets/reranker/{train,val,test}.jsonl`, `scripts/build_reranker_dataset.py` |
| L2.4 | Reranker adapté et versionné | `models/reranker/current/` (`manifest.json`), `scripts/train_reranker.py` |
| L2.5 | Rapport comparatif des métriques | `reports/reranker_comparison.md`, `reports/reranker_metrics.json` |
| L2.6 | Application V2 texte + photographie | `app.py` (onglets Question, Photo, Historique & tickets, Ticket, Système) |
| L3.1 | Workflow LangGraph documenté | `maintidoc/graph.py` (graphe d'états, `interrupt()` pour approbation) |
| L3.2 | Serveur MCP de démonstration | `mcp_server/server.py` (FastMCP, transport stdio) |
| L3.3 | Client MCP intégré | `maintidoc/mcp_client.py` (session stdio persistante) |
| L3.4 | Génération de brouillons de tickets | `maintidoc/maintenance.py`, `maintidoc/ticket_flow.py`, `prompts/ticket_draft_v1.yaml` |
| L3.5 | Validation humaine et contrôles d'accès | `maintidoc/security.py`, `maintidoc/identities.py`, `data/identities.json` |
| L3.6 | Démonstration de bout en bout | `scripts/demo_e2e.py` |
| L4.1 | Bot Telegram opérationnel | `bot/telegram_bot.py` (commandes `/start /ask /analyze /history /tickets /create_ticket /approve /cancel`) |
| L4.2 | Backend FastAPI avec identités | `api/main.py` |
| L4.3 | Docker Compose et guide d'installation | `docker-compose.yml`, `Dockerfile`, `docs/INSTALLATION.md` |
| L4.4 | Tests automatisés et scénarios de sécurité | `tests/` (43 tests), `scripts/evaluate_system.py` |
| L4.5 | Rapport d'évaluation et de performances | `reports/evaluation_report.md`, `reports/evaluation_results.json` |
| L4.6 | Documentation utilisateur et technique | `README.md`, `docs/INSTALLATION.md`, `docs/USER_GUIDE.md` |
| L4.7 | Démonstration et soutenance | `scripts/demo_e2e.py`, `docs/USER_GUIDE.md` (scénario de démo) |

## Résultats observés

Reranker (jeu de test : 121 exemples, séparés par document) :

| Configuration | nDCG@5 | MRR@10 | Top-1 |
| --- | --- | --- | --- |
| Sans reranker | 0.8780 | 0.8347 | 0.6694 |
| Reranker initial | 0.9298 | 0.9050 | 0.8099 |
| Reranker adapté | 0.9573 | 0.9421 | 0.8843 |

Évaluation système (150 scénarios, mode hors ligne déterministe, configuration `adapted`) : 117/150 réussis ; Recall@5 = 0.557, nDCG@5 = 0.495, MRR@10 = 0.474 ; validité des citations 100 % sur 36 réponses sourcées ; 0 échec de sécurité (accès, approbation, injection) ; latence médiane ≈ 252 ms, p95 ≈ 390 ms (sans LLM). Voir `reports/evaluation_report.md`.

Ces résultats sont des mesures observées, pas des garanties. En mode `--live`, la latence inclut le LLM/VLM local (CPU ou GPU) ; le rapport doit être re-mesuré sur le matériel cible. Voir `docs/USER_GUIDE.md` pour les limites.

## Données

Le corpus fourni est placé par `scripts/setup_data.py` :

- `data/pdfs/fine_tuning_sources/` : 33 PDF sources (manuels Epson, pompes KSB/Wilo, INRS, Cramif, fiches internes).
- `data/datasets/fine_tuning/` : `maintidoc_{train,val,test}.json`, `metadonnees_*.json`, `dataset_info.json`, `export.json`, `manifest.csv`, `images/` (138 images extraites de `images.zip`).
- `data/documents/manifest.csv` : métadonnées documentaires (famille, équipements, droits d'accès, licence).

Ces répertoires sont ignorés par Git (usage pédagogique interne, non redistribuable).

## Prompt versionnés

`prompts/answer_v1.yaml`, `prompts/visual_analysis_v1.yaml`, `prompts/evidence_check_v1.yaml`, `prompts/ticket_draft_v1.yaml`. Chaque réponse trace les versions des prompts, du modèle, du reranker et de l'index.
