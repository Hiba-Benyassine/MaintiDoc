# Donnees de fine-tuning locales

Le corpus fourni est importe localement dans `data/datasets/fine_tuning/` :

- `maintidoc_train.json` : 751 exemples
- `maintidoc_val.json` : 170 exemples
- `maintidoc_test.json` : 264 exemples
- `metadonnees_*.json` : metadonnees alignees sur chaque split
- `dataset_info.json`, `export.json` et `manifest.csv` : description et provenance
- `images/` : images referencees par les exemples

Les PDF sources sont dans `data/pdfs/fine_tuning_sources/`. Les chemins
d'images des JSON sont relatifs au dossier du corpus (`images/<nom>.png`).
Les repertoires contenant les donnees sont ignores par Git : le manifeste
indique un usage pedagogique interne, non redistribuable. Ne pas publier ces
fichiers sans verifier les droits applicables.

## Utilisation et limites

Les exemples sont des conversations ShareGPT a trois messages (systeme,
question avec extraits, reponse JSON). Ils peuvent servir de donnees de
supervision pour un modele conversationnel compatible, en conservant la
modalite image lorsque l'exemple la reference.

Ce format ne fournit pas de triplets `requete, passage pertinent, passage
negatif` : il ne suffit donc pas pour fine-tuner le reranker prevu par la
feuille de route MaintiDoc. Ne pas fabriquer ces labels a partir des reponses.

Les memes documents sources apparaissent dans train, validation et test. Ces
splits ne mesurent donc pas la generalisation a des documents ou familles
d'equipements jamais vus. Pour une evaluation fiable, reconstruire les splits
par document ou famille avant de rapporter les metriques.

Ce depot ne contient pas encore de script d'entrainement. Verifier le format,
les licences, les citations et la separation des donnees avant de lancer un
entrainement ou de publier des resultats.
