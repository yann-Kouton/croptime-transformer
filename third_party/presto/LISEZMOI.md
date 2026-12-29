# Presto (code et poids pré-entraînés, tiers)

Fichiers copiés tels quels depuis https://github.com/nasaharvest/presto (licence MIT, voir `LICENSE`) :
`single_file_presto.py` (modèle) et `default_model.pt` (poids pré-entraînés, 3,3 Mo, ex-`data/default_model.pt`).

Référence : Tseng, Cartuyvels, Zvonkov, Purohit, Rolnick, Kerner, *Lightweight, Pre-trained Transformers for Remote Sensing Timeseries*, arXiv:2304.14065.
Ils sont inclus pour que l'archive du projet soit autonome (pas de téléchargement à l'exécution).
Adaptation à TimeSen2Crop : `src/models/presto_classifieur.py` et `src/data/preparation.py` (composites mensuels).
