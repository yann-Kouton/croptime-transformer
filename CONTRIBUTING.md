# Guide de contribution

Ce guide explique comment nous travaillons à deux sur le dépôt, sans nous marcher dessus.

## Répartition du travail

| Qui | Responsabilités |
|---|---|
| **Madoussou** (OUATTARA Madoussou) | Données, découpage par tuile, baselines (Random Forest, TempCNN, LSTM, Transformer standard) |
| **Kouton Vignon Esmel** | Transformer temporel (dates réelles + masque nuages), fusion spectrale–indices (précoce, intermédiaire, tardive), ablations |
| **Ensemble** | État de l'art (au moins 15 références, dont 10 de 2022 à 2026), évaluation finale, rapport IMRaD, soutenance |

## Mise en route

1. Accepter l'invitation au dépôt, puis le cloner :
   ```
   git clone https://github.com/yann-Kouton/croptime-transformer.git
   cd croptime-transformer
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Configurer son identité Git : `git config user.name "..."` et `git config user.email "..."`.
3. Télécharger TimeSen2Crop (https://zenodo.org/records/4715631) dans `data/raw/TimeSen2Crop/`. Ce dossier n'est jamais versionné.

## Branches et pull requests

- `main` reste toujours propre : tout ce qui y est doit s'exécuter.
- Chacun travaille sur sa branche, nommée `type/sujet` :
  - Madoussou : `data/exploration`, `data/decoupage-tuiles`, `baselines/random-forest`, `baselines/tempcnn`...
  - Kouton : `model/transformer-temporel`, `model/fusion`, `ablations/sans-masque`...
  - Ensemble : `redaction/etat-de-lart`, `redaction/rapport`.
- Pour fusionner dans `main`, nous ouvrons une **pull request** que l'autre relit avant de valider. Pas de push direct sur `main`, sauf corrections de fautes dans la documentation.
- Avant de commencer, `git pull` sur `main`. Pour mettre à jour sa branche : `git merge main`.
- Messages de commit courts, à l'infinitif : « Ajouter le découpage par tuile », « Corriger la normalisation ».

## Contrat commun entre les données et les modèles

Pour que les baselines de Madoussou et le Transformer de Kouton soient comparables, le chargeur de données (`src/data/`) fournit toujours les mêmes éléments, par échantillon :

| Élément | Forme | Contenu |
|---|---|---|
| `x` | (T, F) | réflectances (et indices selon la fusion), normalisées avec les statistiques du **train uniquement** |
| `days` | (T,) | jours depuis une date de référence (1er septembre 2017), lus dans le `dates.csv` de la tuile |
| `cloud_mask` | (T,) | `True` quand l'état du pixel n'est pas « clair » (nuage = 1, ombre = 2, neige = 3) |
| `y` | entier | classe de culture (0 à 15) |

T varie d'une tuile à l'autre (dates d'acquisition irrégulières) : le chargeur remplit les séries courtes avec `pad_collate`. Voir `reports/notes_donnees_TimeSen2Crop.md`.

Tous les modèles s'entraînent et s'évaluent sur ce format. Le premier à finir le chargeur le pousse en priorité, car l'autre en dépend.

## Règles de rigueur (imposées par le cahier des charges)

- **Pas de fuite de données.** Le découpage par tuile est écrit **une seule fois** dans `data/splits/split_tuiles.csv` et utilisé par tous les modèles. Ni normalisation ni augmentation calculées sur le test.
- **Même budget pour tous les modèles** : mêmes époques, mêmes données (voir `configs/default.yaml`).
- **3 graines** (0, 1, 2) et résultats en moyenne ± écart-type.
- **Résultats sauvegardés** dans `results/` (un fichier par expérience), pour pouvoir les refaire et les comparer.
- Toute expérience a sa configuration dans `configs/`, jamais de valeurs écrites en dur dans le code.

## Conventions

- **Notebooks et fichiers** nommés par leur contenu, jamais par un numéro : `Rapport_analyse_exploratoire.ipynb`, `Experience_Baseline_TempCNN.ipynb`, `Experience_Ablation_Sans_Masque.ipynb`.
- **Rédaction** (README, rapport, notebooks) à la première personne du pluriel : « nous ».
- **Ne jamais versionner** les données, les poids de modèles (`.pt`, `.pth`) ni de mots de passe ou jetons. Le `.gitignore` couvre déjà les données et les poids.
- Pour les notebooks, vider les sorties volumineuses avant le commit.

## Références et réutilisation

Nous réutilisons, en les citant, des éléments du dépôt PASTIS (licence MIT) : `pad_collate` pour les séries de longueurs variables et l'encodage des dates. Toute référence est ajoutée à `reports/references.md`.
