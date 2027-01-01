# Rapport comparatif du reranker (L2.5)

Jeu de test : 121 exemples verifies, separes par document.
Candidats : 1 passage pertinent + 1 negatif difficile par question.
L'ordre 'sans reranker' est l'ordre de la recherche lexicale (recouvrement de tokens).

| Configuration | nDCG@5 | MRR@10 | Top-1 | Exemples |
| --- | --- | --- | --- | --- |
| none (sans-reranker) | 0.8780 | 0.8347 | 0.6694 | 121 |
| initial (pretrained-initial) | 0.9298 | 0.9050 | 0.8099 | 121 |
| adapted (maintidoc-reranker-v1) | 0.9573 | 0.9421 | 0.8843 | 121 |

## Detail par famille d'equipement

### none

| Famille | n | nDCG@5 | MRR@10 |
| --- | --- | --- | --- |
| imprimante | 87 | 0.8855 | 0.8448 |
| pompe | 34 | 0.8589 | 0.8088 |

### initial

| Famille | n | nDCG@5 | MRR@10 |
| --- | --- | --- | --- |
| imprimante | 87 | 0.9321 | 0.9080 |
| pompe | 34 | 0.9240 | 0.8971 |

### adapted

| Famille | n | nDCG@5 | MRR@10 |
| --- | --- | --- | --- |
| imprimante | 87 | 0.9661 | 0.9540 |
| pompe | 34 | 0.9349 | 0.9118 |

## Limites

- Les etiquettes viennent des citations du corpus pedagogique verifie ; ce ne sont pas des annotations humaines independantes.
- Un seul negatif difficile par question dans ce test ; les metriques mesurent surtout la capacite a distinguer deux passages proches.
- Les resultats observes ne constituent pas une garantie de generalisation a d'autres equipements.
