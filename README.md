# projet_generative_ai

Évaluation de `google/gemma-3-12b-it` (4 bits NF4) sur un corpus réglementaire maritime français, à quatre niveaux de complexité :

| Niveau | Notebook | Description |
|---|---|---|
| 0 | [niveau_0_llm_seul_V2.ipynb](notebooks/niveau_0_llm_seul_V2.ipynb) | LLM seul, sans document ni outil (référence). |
| 1 | [niveau_1_rag_V2.ipynb](notebooks/niveau_1_rag_V2.ipynb) | RAG hybride : BM25 + embeddings BAAI/bge-m3, fusion RRF, reranking BAAI/bge-reranker-v2-m3, citations `[n]`. |
| 2 | [niveau_2_agent.ipynb](notebooks/niveau_2_agent.ipynb) | Agent outillé : recherche, consultation d'article, calcul de catégorie de navigation, enregistrement de déclaration avec confirmation utilisateur. |
| 3 | [niveau_3_agent.ipynb](notebooks/niveau_3_agent.ipynb) | Extension : niveau 2 + autocorrection des citations (relecture par le modèle). |

Le projet est rendu dans le cadre du module Gen AI (ECE, ING5). Le sujet complet est dans [Projet_IA_Generative_DATAIA_app (1).pdf](Projet_IA_Generative_DATAIA_app%20(1).pdf).

## Structure

```
projet_generative_ai/
├── notebooks/
│   ├── niveau_0_llm_seul_V2.ipynb   # N0
│   ├── niveau_1_rag_V2.ipynb        # N1
│   ├── niveau_2_agent.ipynb         # N2 (version Colab)
│   └── niveau_3_agent.ipynb         # N3 (version Colab, autocorrection)
├── ressources/                      # Corpus : SHOM1.pdf, SHOM2.pdf, RIPAM.pdf, Division 240.pdf
├── data - test/
│   └── test.csv                     # Jeu de test (50 cas)
├── resultat/
│   ├── results_niveau_*.csv         # Sorties brutes par niveau
│   └── rapport_metrics/             # Tableaux agrégés pour le rapport
└── merge_result.ipynb               # Fusion des résultats et calcul des métriques (pass^k)
```

## Corpus

Quatre PDF réglementaires : deux parties du SHOM (SHOM1, SHOM2), le RIPAM et la Division 240. SHOM1 est chiffré en AES : la lecture nécessite `cryptography`.

Le découpage produit 299 extraits sur Colab (Division 240 : 61, RIPAM : 63, SHOM1 : 121, SHOM2 : 54) ; la version locale du N1 en produit 321.

## Jeu de test

`data - test/test.csv` contient 50 cas, écrits avant la mesure :

| Type | Nombre | Ce qu'il vérifie |
|---|---|---|
| Documentaire | 27 | Recherche et réponse dans les documents |
| Multi-étapes | 10 | Plusieurs recherches ou outils |
| Sans réponse | 7 | « Je ne sais pas » au bon moment (hors périmètre) |
| Ambigu | 6 | Demande de précision |

Répartition par difficulté : 12 faciles, 22 moyens, 16 difficiles.

Le plan prévoyait 45 cas (25, 10, 5 et 5). Les 5 cas ajoutés ne sont pas encore documentés ici : à compléter avec la date et la raison de l'ajout.

## Protocole

- Modèle : `google/gemma-3-12b-it`, quantifié en 4 bits NF4 (bitsandbytes).
- Graine : `SEED = 42`.
- Génération déterministe : `do_sample=False`, 2 048 tokens maximum.
- Exactitude par mots-clés : réussie si au moins 75 % des mots attendus sont présents, ou bon refus hors sujet.
- Mesures complémentaires : citation exacte des articles, refus et faux refus, tokens, latence.
- Niveau 1 : Recall@K (K de 8 à 12), validité des indices `[n]`, lien avec le bon extrait, et note sur 1 donnée par le même modèle en juge automatique.
- Niveaux 2 et 3 : réussite de la tâche (bons outils, confirmation respectée), nombre d'étapes, erreurs de format JSON, exécution ou non de l'action irréversible.

Pass^3 : chaque cas est joué trois fois. Avec un décodage déterministe, les trois essais sont identiques, donc pass^3 = pass@1. Une mesure de robustesse demanderait un échantillonnage contrôlé, qui n'a pas été retenu pour cette version.

## Installation

Dépendances utilisées par les notebooks :

```bash
pip install torch transformers accelerate bitsandbytes sentence-transformers pypdf pdfplumber cryptography pandas tqdm
```

- `pdfplumber` est optionnel : sans lui, le N1 se replie sur `pypdf` (déduplication et découpe des colonnes désactivées).
- `cryptography` est nécessaire pour lire `SHOM1.pdf`.
- `bitsandbytes` et Gemma en 4 bits nécessitent un GPU CUDA.

Accès au modèle : `google/gemma-3-12b-it` est un dépôt protégé. Il faut accepter ses conditions sur Hugging Face, créer un token en lecture et l'authentifier (`huggingface_hub.login`). Le token ne doit jamais être écrit dans le code.

## Exécution

### Ordre

1. **N0** : `notebooks/niveau_0_llm_seul_V2.ipynb` (écrit `resultat/results_niveau_0_v2.csv`).
2. **N1** : `notebooks/niveau_1_rag_V2.ipynb` (écrit `resultat/results_niveau_1_v3.csv`). Les N2 et N3 lisent ce fichier pour la comparaison ; le dépôt contient actuellement `results_niveau_1_v2.csv`, à renommer ou à regénérer avant de lancer N2 ou N3.
3. **N2** et **N3** : sur Colab GPU, ou en local si une carte CUDA est disponible (voir ci-dessous).
4. **`merge_result.ipynb`** : fusion des CSV et calcul des métriques.

### Pourquoi N2 et N3 sont dupliqués pour Colab

Colab ne permet pas d'avoir plusieurs notebooks dans un même environnement d'exécution : le modèle chargé et les variables de l'un ne sont pas accessibles aux autres. Le pont vers les cellules du N1 par `exec` ré-exécutait donc tout le N1 (chargement du modèle compris) et ne réutilisait pas ses sorties. Les cellules 1 à 8 du N1 ont donc été copiées directement dans les notebooks N2 et N3, puis adaptées à Colab :

- chemins relatifs à la racine (`ressources`, `data - test/test.csv`, `resultat/...`) ; sur Colab, le répertoire courant est `/content` et `../` ne pointe pas vers le projet ;
- `RESULTS_PATH` est redéfini après la copie des cellules du N1, pour ne pas écraser les résultats du N1.

Le N3 est une copie du N2 avec l'autocorrection activée (`USE_SELF_CHECK = True`) ; il écrit `resultat/results_niveau_3.csv`. Les deux notebooks sont donc identiques à l'exception de ce drapeau et du nom de leur fichier de sortie. Les modifications doivent être reportées dans les deux en cas de correction commune.

### Exécution locale (GPU CUDA)

Si la machine dispose d'une carte graphique NVIDIA compatible CUDA (assez de mémoire pour Gemma 12B en 4 bits), les notebooks N2 et N3 peuvent tourner en local : il n'est pas nécessaire de passer par Colab. La duplication décrite ci-dessus ne concerne que l'environnement Colab.

- Les chemins des notebooks N2 et N3 sont relatifs à la racine du projet. Il faut donc que le répertoire de travail du noyau soit la racine (ouvrir le notebook depuis la racine, ou adapter les chemins en local) ; sinon `ressources/` et `resultat/` ne sont pas trouvés depuis `notebooks/`.
- Les étapes sont les mêmes que sur Colab : accès Hugging Face, puis exécution des cellules dans l'ordre.

Structure attendue sur Colab (à la racine) :

```
niveau_1_rag_V2.ipynb   (ou notebooks/ en local)
ressources/
data - test/test.csv
resultat/
```

### Lancer le N2 ou le N3 sur Colab

1. Ouvrir le notebook sur Colab, avec un runtime GPU (T4 minimum pour Gemma 12B en 4 bits).
2. Configurer `HF_TOKEN` dans les secrets Colab, puis exécuter la cellule de connexion Hugging Face.
3. Exécuter les cellules dans l'ordre. Le chargement du modèle (`n2-n1-cell-6`) est la partie la plus longue : ne pas le relancer si le runtime reste ouvert.
4. Les cellules `n2-config`, `n2-loop`, `n2-sanity` et `n2-run` peuvent être relancées sans recharger le modèle.

Les déclarations écrites par l'outil `enregistrer_declaration_sortie` sont enregistrées dans `declarations_n2.jsonl`, réinitialisé à chaque essai.

## Résultats

Résultats agrégés dans [resultat/rapport_metrics/tableau_global.csv](resultat/rapport_metrics/tableau_global.csv).

| Niveau | Exactitude (mots-clés) | Abstention hors corpus | Faux refus | Tâche réussie | Tokens moyens | Latence moyenne |
|---|---|---|---|---|---|---|
| 0 : LLM seul | 8 % | 28,6 % | 0/43 | — | 343 | 8,73 s |
| 1 : RAG | 44 % | 100 % | 3/43 | — | 5 584 | 13,17 s |
| 2 : Agent | 14 % | 85,7 % | 26/86 | 44 % | 1 213 | 37,86 s |
| 3 : Agent + autocorrection | 14 % | 85,7 % | 13/43 | — | 1 213 | 38,89 s |

- Niveau 1 : le juge automatique donne un verdict favorable à 64 % des réponses (score moyen 0,814), et le Recall@K atteint 74,2 %.
- Niveau 2 : jeu de 100 lignes (2 essais par cas). Le juge donne un verdict favorable à 44 % des réponses (score moyen 0,532), et 85,7 % des cas hors corpus sont refusés. Le taux de réussite de la tâche (bons outils, confirmation respectée) est de 44 %.
- Niveau 3 : une seule passe par cas (50 lignes). Le juge donne le même verdict que le niveau 2 (44 %, score 0,532).
- Pass^3 n'est pas renseigné pour N2 et N3 : il demande trois essais par cas, alors que N2 n'en a que deux.
- Les colonnes de passages récupérés et de citations valides sont à 0 pour N2 et N3 ; elles sont à vérifier avant d'être commentées dans le rapport.

## Limites

- Décodage déterministe : pass^3 = pass@1, voir Protocole.
- Taille du jeu de test : 50 cas, avec 5 cas ajoutés après le plan initial.
- Juge automatique : le même modèle juge ses propres réponses.
- Seuils de navigation (6 et 60 milles) : repris de la Division 240, à vérifier sur le texte source.
- Colonnes d'outils (`outil_attendu`, `arguments_attendus`, `confirmation_attendue`) : à compléter pour les 10 cas multi-étapes.
- Notebooks N2 et N3 : exécutés sur Colab GPU ; le N2 a deux essais par cas au lieu de trois, ce qui empêche le calcul de pass^3.
