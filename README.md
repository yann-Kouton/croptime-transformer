# croptime-transformer

Classification des types de cultures par séries temporelles Sentinel-2 : Transformer temporel et fusion spectrale–phénologique.

Projet 3 de Deep Learning, Master 2 Data Science & IA, Université Félix Houphouët-Boigny (groupe 9).

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yann-Kouton/croptime-transformer/blob/main/notebooks/Execution_Colab.ipynb)

## Notebooks

| Notebook | Rôle |
|---|---|
| [`notebooks/Execution_Colab.ipynb`](https://colab.research.google.com/github/yann-Kouton/croptime-transformer/blob/main/notebooks/Execution_Colab.ipynb) | Lance toutes les expériences sur un GPU gratuit (lien « Ouvrir dans Colab » ci-dessus) |
| [`notebooks/Rapport_analyse_exploratoire.ipynb`](notebooks/Rapport_analyse_exploratoire.ipynb) | Analyse exploratoire des données (sorties incluses) |

## Objectif
Nous classons chaque pixel par type de culture à partir de sa série temporelle Sentinel-2, puis nous vérifions que le modèle généralise à des tuiles et à une année jamais vues.

## Données
TimeSen2Crop (environ 1,1 Go, 16 classes, 15 tuiles d'Autriche, sept. 2017 – août 2018) : https://zenodo.org/records/4715631
Placer les fichiers dans `data/raw/TimeSen2Crop/` (non versionné).

## Méthodes
- Baselines : Random Forest, TempCNN, LSTM, Transformer standard.
- Méthode proposée : Transformer temporel avec encodage des dates réelles et masque des dates nuageuses.
- Fusion spectrale / indices (NDVI, NDRE, NDWI) : précoce, intermédiaire, tardive.

## Protocole
Découpage par tuile enregistré dans `data/splits/`, 3 graines, résultats en moyenne ± écart-type, test de McNemar ou Wilcoxon, ablations, test sur l'année suivante.

## Structure
```
configs/      configuration des expériences
data/         données brutes (non versionnées) et découpages
notebooks/    Rapport_analyse_exploratoire, expériences
src/          code (data, models, evaluation)
results/      résultats des expériences
reports/      rapport IMRaD
```

## Installation
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Références
Sainte Fare Garnot et al., U-TAE (ICCV 2021) et pixel-set encoder (CVPR 2020), dépôt PASTIS (MIT) dont nous réutilisons `pad_collate` et l'encodage des dates.

## Soumission et reproductibilité

L'archive `Groupe9_Projet1_Deep_Learning.zip` (créée par `python creer_archive.py`) contient le code, les configurations, le découpage par tuile, tous les résultats, le rapport, les notebooks, le meilleur modèle et le fichier de données compact `data/processed/timesen2crop_sub.npz` (empreinte SHA-256 dans le fichier `.sha256`). Les 1,1 Go de données brutes n'en font pas partie.

```
python -m venv .venv && source .venv/bin/activate      # sous Windows : .venv\Scripts\activate
pip install -r requirements.txt
python reproduire_tout.py --verifier                    # contrôle rapide de l'installation
python reproduire_tout.py                               # reproduction complète des tableaux et des figures
```

- La reproduction complète dure environ 1 heure 15 sur un GPU Tesla T4 (temps mesurés sur Colab) et bien plus sur processeur seul.
- Sur GPU, les résultats peuvent différer de quelques millièmes de ceux du rapport.
- **Le fichier `.npz` fourni est celui utilisé pour tous les résultats du rapport.** Reconstruit depuis les données brutes (`python -m src.data.build_dataset ...`), le sous-échantillon est maintenant tiré dans un ordre fixe (graine 0), donc reproductible d'une machine à l'autre ; mais le fichier fourni a été construit avant cet ajustement : une reconstruction peut en différer légèrement, et ses résultats aussi.
- Versions des bibliothèques de l'exécution du rapport : `requirements.txt` et `results/*/environnement.json`.

## Reproduire les résultats

```
pip install -r requirements.txt
# 1. Construire le sous-échantillon (lit les dossiers ou archives de TimeSen2Crop, sans tout copier)
python -m src.data.build_dataset --sources data/raw/TimeSen2Crop --max-par-tuile-classe 400 --sortie data/processed/timesen2crop_sub.npz
# 2. Ouvrir notebooks/Rapport_analyse_exploratoire.ipynb
```

Le découpage par tuile est dans `data/splits/split_tuiles.csv` (voir `reports/notes_decoupage.md`). Les figures, les notes et le rapport (format Word) sont dans `reports/`.

## Entraîner et évaluer

Tous les modèles passent par le même script (même découpage, même budget d'époques, 3 graines) :

```
python -m src.train --model rf
python -m src.train --model tempcnn
python -m src.train --model lstm
python -m src.train --model transformer_standard
python -m src.train --model transformer_temporel
python -m src.train --model transformer_temporel --sans-masque   # ablation
python -m src.train --model transformer_temporel --sans-dates    # ablation
python -m src.train --model transformer_temporel --sans-ponderation   # ablation de la pondération des classes
python -m src.train --model fusion_precoce                       # fusion spectre + indices (NDVI, NDRE, NDWI)
python -m src.train --model fusion_intermediaire
python -m src.train --model fusion_tardive
python -m src.train --model presto                               # réglage fin de Presto (modèle de fondation pré-entraîné)
python -m src.train --model presto --sans-preentrainement        # même modèle initialisé au hasard
python -m src.evaluation.resume                                  # tableau de toutes les expériences
python -m src.evaluation.comparaison --a Experience_Transformer_Temporel --b Experience_Baseline_TempCNN
python -m src.evaluation.robustesse                              # perte de macro-F1 quand on retire des dates (nuages simulés)
python -m src.evaluation.attention --exp Experience_Transformer_Temporel --seed 0   # attention par classe et par période
python -m src.evaluation.occlusion --exp Experience_Transformer_Temporel --seed 0   # vérifie l'attention en retirant les dates les plus regardées
python demo.py --tuile 2019_33UVP --n 8                          # démonstration sur des séries jamais vues (soutenance)
```

Pour tout lancer sur un GPU gratuit : [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yann-Kouton/croptime-transformer/blob/main/notebooks/Execution_Colab.ipynb)

Les résultats sont écrits dans `results/<expérience>/` (métriques par graine, prédictions, configuration utilisée, environnement). Les poids du meilleur modèle final se déposent dans `models/best/`.

## Du rapport aux commandes

| Élément du rapport | Commande ou fichier |
|---|---|
| Sections 1 à 9 (analyse exploratoire), figures 1 à 4 | `notebooks/Rapport_analyse_exploratoire.ipynb` |
| Découpage par tuile | `data/splits/split_tuiles.csv`, justifié dans `reports/notes_decoupage.md` |
| Tableau 10.2 (comparaison) et 10.6 (coût de calcul), figures 5 à 7 | `python -m src.train ...` puis `python -m src.evaluation.resume` (`results/Tableau_resultats.md`) |
| Tableau 10.3 (McNemar) | `python -m src.evaluation.comparaison --a ... --b ...` |
| Perte de performance sans dates | `python -m src.evaluation.robustesse` (`results/Tableau_robustesse.md`) |
| Figures de la fusion et de l'occlusion | `python -m src.evaluation.figures` (`results/figures/`) |
| Explicabilité | `python -m src.evaluation.attention` (`results/figures/`), vérifiée par `python -m src.evaluation.occlusion` (`results/Tableau_occlusion.md`) |
| Presto (bonus) | `python -m src.train --model presto` ; code et poids dans `third_party/presto/` (licence MIT) |
| Fusion spectre–indices | `python -m src.train --model fusion_precoce` (ou `fusion_intermediaire`, `fusion_tardive`) |
| Démonstration de soutenance | `python demo.py` (séries jamais vues, tuiles de test, depuis les données brutes) |
| Exécution sur GPU | `notebooks/Execution_Colab.ipynb` |

## Contribuer
Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour la répartition du travail, les branches et les règles de rigueur.

## Auteurs
Kouton Vignon Esmel et OUATTARA Madoussou.
