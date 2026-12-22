# Références (état de l'art)

Objectif du cahier des charges : au moins 15 références, dont 10 de 2022 à 2026. Liste actuelle : **15 références, dont 10 de 2022 à 2026**.

Colonne « Vérif. » : OK = titre, auteurs et source confirmés par une recherche ; à vérifier = une information (auteurs, revue, pages) reste à confirmer avant de la mettre dans la bibliographie finale.

## De 2022 à 2026

| # | Référence | Année | Lien | Apport pour notre projet | Vérif. |
|---|---|---|---|---|---|
| 1 | Yuan, Lin, Liu, Hang, Zhou. *SITS-Former : a pre-trained spatio-spectral-temporal representation model for Sentinel-2 time series classification*. Int. J. Appl. Earth Obs. Geoinf. 106:102651 | 2022 | https://doi.org/10.1016/j.jag.2021.102651 | Transformer pré-entraîné sur Sentinel-2, imputation des données manquantes comme tâche de pré-entraînement | OK |
| 2 | Cai, Bi, Nicholl. *Tampered VAE for improved satellite image time series classification* (Pyramid Time-Series Transformer) | 2022 | https://arxiv.org/abs/2203.16149 | Transformer qui travaille seulement sur la dimension temporelle, moins de mémoire GPU | à vérifier (revue) |
| 3 | Tarasiou, Chavez, Zafeiriou. *ViTs for SITS : Vision Transformers for Satellite Image Time Series* (TSViT). CVPR, pp. 10418-10428 | 2023 | https://arxiv.org/abs/2301.04944 | Encodages positionnels temporels propres à la date d'acquisition | OK |
| 4 | Tseng, Cartuyvels, Zvonkov, Purohit, Rolnick, Kerner. *Lightweight, Pre-trained Transformers for Remote Sensing Timeseries* (Presto) | 2023 | https://arxiv.org/abs/2304.14065 | Transformer léger sur séries au pixel, gère les dates manquantes ; sert au bonus Presto | OK |
| 5 | *Revisiting the Encoding of Satellite Image Time Series* (Exchanger) | 2023 | https://arxiv.org/abs/2305.02086 | Séries vues comme ensembles d'observations, gestion de l'irrégularité temporelle | à vérifier (auteurs, revue) |
| 6 | Miller, Pelletier, Webb. *Deep Learning for Satellite Image Time Series Analysis : A Review*. IEEE Geosci. Remote Sens. Mag. | 2024 | https://arxiv.org/abs/2404.03936 | Revue de référence sur le deep learning pour les séries temporelles satellitaires | OK (revue à vérifier) |
| 7 | Dempster, Foumani, Tan, Miller, Mishra, Salehi, Pelletier, Schmidt, Webb. *MONSTER : Monash Scalable Time Series Evaluation Repository*. J. Data-centric Mach. Learn. Res. | 2025 | https://arxiv.org/abs/2502.15122 | Benchmark qui inclut TimeSen2Crop, avec découpage par tuile | OK |
| 8 | Astruc, Gonthier, Mallet, Landrieu. *AnySat : One Earth Observation Model for Many Resolutions, Scales, and Modalities*. CVPR | 2025 | https://arxiv.org/abs/2412.14123 | Modèle de fondation évalué sur TimeSen2Crop : point de comparaison | OK |
| 9 | Tseng, Fuller, Reil, Herzog, Beukema, Bastani, Green, Shelhamer, Kerner, Rolnick. *Galileo : Learning Global and Local Features in Pretrained Remote Sensing Models*. ICML | 2025 | https://arxiv.org/abs/2502.09356 | Modèle de fondation multimodal sur séries au pixel | OK |
| 10 | *From Time-series Generation, Model Selection to Transfer Learning : A Comparative Review of Pixel-wise Approaches for Large-scale Crop Mapping* | 2025 | https://arxiv.org/abs/2507.12590 | Compare les prétraitements des séries et les modèles pour la cartographie au pixel | à vérifier (auteurs) |

## Avant 2022

| # | Référence | Année | Lien | Apport pour notre projet | Vérif. |
|---|---|---|---|---|---|
| 11 | Weikmann, Paris, Bruzzone. *TimeSen2Crop : a million labeled samples dataset of Sentinel 2 image time series for crop-type classification*. IEEE JSTARS 14:4699-4708 | 2021 | https://doi.org/10.1109/JSTARS.2021.3073965 | Notre jeu de données | OK |
| 12 | Pelletier, Webb, Petitjean. *Temporal Convolutional Neural Network for the classification of satellite image time series* (TempCNN). Remote Sensing 11(5):523 | 2019 | https://arxiv.org/abs/1811.10166 | Baseline CNN 1D | OK (auteurs à confirmer) |
| 13 | Rußwurm, Pelletier, Zollner, Lefèvre, Körner. *BreizhCrops : a time series dataset for crop type mapping* | 2020 | https://arxiv.org/abs/1905.11893 | Autre jeu de référence pour la classification de cultures par séries | OK (revue à vérifier) |
| 14 | Sainte Fare Garnot, Landrieu, Giordano, Chehata. *Satellite Image Time Series Classification with Pixel-Set Encoders and Temporal Self-Attention*. CVPR | 2020 | https://arxiv.org/abs/1911.07757 | Attention temporelle pour les cultures | à vérifier (lien) |
| 15 | Sainte Fare Garnot, Landrieu. *Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks* (U-TAE). ICCV | 2021 | https://arxiv.org/abs/2107.07933 | L-TAE, base de notre encodage des dates | à vérifier (lien) |

## À ajouter si possible
Chercher une référence de 2026, une référence sur la fusion de bandes spectrales et d'indices (NDVI, NDRE), et une sur les tests statistiques entre classifieurs (McNemar).
