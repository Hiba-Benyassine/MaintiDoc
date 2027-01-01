# Guide utilisateur et technique

## 1. Utiliser l'interface Streamlit V2

Lancez `streamlit run app.py`. Dans la barre latérale :

- choisissez une **identité** de démonstration (les permissions sont vérifiées côté serveur) ;
- choisissez la **configuration de recherche** : sans reranker, reranker initial ou reranker adapté ;
- vérifiez l'état de l'index et d'Ollama.

### Onglet Question

Posez une question documentaire. Options : sélectionner un équipement (filtre de pertinence), consulter l'historique et les tickets via MCP, préparer un ticket.

La réponse affiche : le statut (`answered`, `needs_clarification`, `insufficient`, `blocked`, `error`), la réponse, les **citations** (document, page, élément/article), les **incertitudes** et la **question de clarification** éventuelle. Le panneau « Traçabilité » montre les versions (modèle, prompts, reranker, index), les appels MCP/modèle et la durée.

### Onglet Photo

Téléversez une photographie (jpg, png, webp, ≤ 5 Mo) et posez une question. Qwen2.5-VL-7B décrit l'image (équipement supposé, identifiable ou non, observations, texte visible, incertitudes). Le RAG multimodal recherche le texte et les figures, fusionne les résultats et les reclasse. Le panneau « Analyse visuelle structurée » montre la sortie du VLM.

- Si la photo est illisible ou ambiguë, l'assistant demande une clarification (par exemple photographier la plaque signalétique) au lieu de deviner.
- Une ressemblance visuelle ne suffit jamais à confirmer un diagnostic.

### Onglet Historique & tickets

Choisissez un équipement puis « Consulter l'historique » ou « Tickets ouverts ». Les appels passent par le serveur MCP (`get_equipment_history`, `get_open_tickets`). Un équipement hors du périmètre de l'utilisateur renvoie un refus explicite (`forbidden`).

### Onglet Ticket

1. Renseignez l'équipement, le titre et la description, puis « Préparer le brouillon ». **Aucun ticket n'est créé à cette étape.**
2. Vérifiez le contenu exact et l'empreinte (hash) affichés.
3. « Approuver et créer le ticket » : le serveur MCP vérifie le jeton d'approbation (signé, lié à l'utilisateur et au contenu exact, usage unique, expiration 15 min) puis crée le ticket (`create_ticket`).
4. « Annuler le brouillon » : aucun ticket n'est créé.

Un brouillon ne peut être approuvé que par l'utilisateur qui l'a préparé. Un doublon d'approbation renvoie le même ticket (idempotence).

Le même cycle existe dans le workflow LangGraph : une demande « Prépare un ticket pour P-101 : ... » interrompt le workflow (`interrupt`) et affiche le brouillon à approuver ou refuser.

### Onglet Système

Affiche l'état de l'index, les versions des modèles/prompts/r eranker, les budgets et les rapports (`reports/reranker_comparison.md`, `reports/evaluation_report.md`). Permet d'ajouter un PDF local à l'index textuel et de reconstruire l'index multimodal.

## 2. Bot Telegram

Commandes : `/start`, `/ask <question>`, `/analyze` (envoyer une photo avec légende), `/history <id>`, `/tickets <id>`, `/create_ticket <id> <description>`, `/approve`, `/cancel`.

L'identité applicative est résolue **côté serveur** à partir de l'identifiant Telegram lié dans `data/identities.json`. Un compte non lié reçoit un refus (HTTP 403). Les actions non autorisées (équipement hors site, rôle insuffisant, approbation par un autre utilisateur) sont bloquées par l'API et le serveur MCP.

## 3. API FastAPI

| Méthode | Route | Rôle |
| --- | --- | --- |
| GET | `/health` | état (index, Ollama, modèles) |
| GET | `/me` | identité et permissions |
| POST | `/ask` | question texte (+ image base64 optionnelle) |
| POST | `/analyze` | analyse d'une photographie |
| POST | `/workflow/resume` | reprendre après interruption (approbation/refus) |
| GET | `/history/{equipment_id}` | historique (MCP) |
| GET | `/tickets/{equipment_id}` | tickets ouverts (MCP) |
| POST | `/tickets/draft` | créer un brouillon |
| POST | `/tickets/approve` | approuver et créer |
| POST | `/tickets/cancel` | annuler un brouillon |

Authentification : `Authorization: Bearer <jeton>` ou en-têtes bot `X-Telegram-User-Id` + `X-Bot-Token`. Documentation interactive : `http://localhost:8000/docs`.

## 4. Workflow LangGraph (technique)

`maintidoc/graph.py` :

```
START -> verify_access -> analyze_request -> retrieve -> consult_mcp -> build_answer
      -> evidence_check -> [prepare_ticket -> await_approval(interrupt) -> create_ticket | cancel_ticket]
      -> finalize -> END
```

- `verify_access` : résout l'identité, initialise les budgets.
- `analyze_request` : VLM si image, détection équipement / demande de ticket / consultation, détection d'injection.
- `retrieve` : recherche BM25 + figures CLIP, fusion RRF, reranking, filtrage documentaire par rôle.
- `consult_mcp` : appels MCP bornés (3 max).
- `build_answer` : prompt `answer_v1` avec Ollama, sinon repli extractif déterministe ; validation des citations contre les extraits récupérés.
- `evidence_check` : une réponse `answered` sans citation vérifiable devient `insufficient`.
- `prepare_ticket` / `await_approval` : brouillon puis `interrupt()` ; la reprise `Command(resume={approved, content_hash, actor_token})` crée le ticket via MCP seulement si le hash correspond.
- `finalize` : valide `AnswerResponse` (Pydantic) et ajoute les métadonnées de traçabilité.

## 5. Reranker adapté (technique)

- Jeu : `data/datasets/reranker/` — 1 013 triplets (question, extrait cité pertinent, négatif difficile), séparés par document (769 / 123 / 121).
- Entraînement : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, 1 époque, CPU, sauvegarde `models/reranker/current` avec `manifest.json` (version `maintidoc-reranker-v1`, SHA-256 des poids).
- Métriques : `reports/reranker_comparison.md`.

## 6. Sécurité, limites et précautions

- **Pas de pilotage machine ni de diagnostic garanti** : l'assistant est documentaire.
- **Approbation humaine obligatoire** avant toute création de ticket ; le contenu exact est lié au jeton signé.
- **Secrets** : injectés par `.env`, exclus de Git ; `data/identities.json` ne contient que des hachages.
- **Documents non fiables** : traités comme des données ; les motifs d'injection sont détectés, signalés et ignorés (aucun appel réseau externe dans le workflow hors ligne).
- **Limites connues** :
  - les manuels Epson sont quasi identiques d'un modèle à l'autre : une question sans modèle précis peut citer un manuel voisin au contenu équivalent ;
  - le mode hors ligne déterministe mesure la récupération, les citations, les contrôles d'accès et l'approbation, mais pas la qualité rédactionnelle du LLM ;
  - les métriques du reranker viennent de citations du corpus pédagogique, pas d'annotations humaines indépendantes ;
  - la latence en mode réel dépend du matériel (CPU/GPU) et doit être mesurée avec `python scripts/evaluate_system.py --live` ;
  - l'absence d'échec dans le jeu de test n'est pas une garantie générale de sécurité ;
  - les brouillons et sessions du workflow sont en mémoire du processus (fichiers pour les brouillons) : un redémarrage de l'API perd les sessions en attente.

## 7. Scénario de démonstration (soutenance)

1. `python scripts/demo_e2e.py --offline` (ou sans `--offline` avec Ollama) — ou l'interface Streamlit.
2. Poser une question texte : réponse sourcée (document, page).
3. Onglet Photo : photo identifiable → réponse sourcée avec figure ; photo ambiguë → clarification explicite.
4. Consulter l'historique de P-101 via MCP.
5. Préparer un ticket, montrer le contenu exact et le hash, approuver, montrer le ticket créé.
6. Montrer un accès refusé (`tech.casa` sur P-103) et une tentative d'injection bloquée.
7. Présenter les métriques (`reports/reranker_comparison.md`, `reports/evaluation_report.md`) et les limites.
