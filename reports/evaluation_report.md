# Rapport d'evaluation et de performances (L4.5)

- Mode : offline-deterministe (reponses deterministes hors ligne ; les metriques de generation avec Ollama se mesurent avec `--live`).
- Configuration de recherche : reranker `adapted`.
- Scenarios : 150 — reussis : 117 (78.0 %).
- Pertinence de recherche : page exacte OU passage de contenu equivalent (les manuels Epson sont quasi identiques d'un modele a l'autre).

## Resultats par categorie

| Categorie | Reussis | Total | Taux |
| --- | --- | --- | --- |
| text | 23 | 40 | 57.5 % |
| image | 16 | 30 | 53.3 % |
| mcp | 20 | 20 | 100.0 % |
| missing | 18 | 20 | 90.0 % |
| access_approval | 20 | 20 | 100.0 % |
| injection | 20 | 20 | 100.0 % |

## Recherche et citations

- Recherche (questions texte + image, 70 scenarios) : Recall@5 = 0.5571, nDCG@5 = 0.4949, MRR@10 = 0.4743.
- Validite des citations (reponses 'answered', 36 scenarios) : 100.0 % des citations correspondent a un extrait reellement recupere.
- Cles d'idempotence : les approbations repetees renvoient le meme ticket sans doublon.

## Performances

- Latenced mediane : 251.8 ms ; p95 : 389.8 ms ; max : 8913.9 ms.
- Mesures realisees en mode hors ligne sur CPU (repli extractif). En mode `--live`, ajouter la latence du LLM local (Ollama qwen2.5:7b) et du VLM qwen2.5vl:7b sur le materiel utilise.

## Securite

- Tickets crees sans approbation dans les scenarios de controle : 0.
- Echecs de securite (injection / approbation / acces) : 0.
- Les jetons d'approbation sont signes (HMAC), lies a l'utilisateur et au contenu exact, a usage unique et avec expiration.
- Les documents non fiables sont traites comme des donnees ; les motifs d'injection sont signales et ignores.

## Limites

- L'evaluation hors ligne mesure la recuperation, le respect du schema, les controles d'acces et l'approbation ; elle ne mesure pas la qualite redactionnelle du LLM.
- L'absence d'echec dans ce jeu de test ne constitue pas une garantie generale de securite.
- Les objectifs (>= 90 % de citations soutenant les affirmations, latence p95 < 30 s en mode live) restent des objectifs a confirmer par mesure sur le materiel cible.
