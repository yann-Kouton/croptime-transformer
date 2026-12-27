# Meilleur modèle

`Transformer_Temporel_graine0.pt` : poids du Transformer temporel (méthode proposée), graine 0, choisie sur le macro-F1 de **validation** (0,859 contre 0,849 et 0,848 pour les graines 1 et 2).
Scores de cette graine : macro-F1 test 0,844 ; test sur l'année suivante 0,813.

Chargement : `TemporalTransformer(9, 16, d_model=128, n_heads=4, n_layers=3)` puis `load_state_dict(torch.load(chemin))`. Configuration complète dans `results/Experience_Transformer_Temporel/config_utilisee.yaml`.
