# Découpage par tuile

Fichier : `data/splits/split_tuiles.csv`, identique pour tous les modèles (règle « pas de fuite »).

| Ensemble | Tuiles | Échantillons retenus |
|---|---|---|
| train | 33TUM, 33TUN, 33TVM, 33TVN, 33TWN, 33TXN, 33UWP, 33UWQ, 33UXP | 42 454 |
| val | 32TQT, 33TWM, 33UUP | 10 785 |
| test | 32TNT, 32TPT, 33UVP | 9 768 |
| test_annee_suivante | 2019_33UVP | 5 763 |

Effectifs retenus par classe (400 au plus par tuile et par classe) :

| Classe | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 2060 | 3600 | 3600 | 2674 | 2059 | 2555 | 3163 | 603 | 2608 | 2099 | 2125 | 3463 | 2993 | 3288 | 2412 | 3152 |
| val | 448 | 1200 | 1200 | 613 | 214 | 807 | 876 | 90 | 808 | 432 | 354 | 824 | 867 | 864 | 87 | 1101 |
| test | 401 | 1200 | 1200 | 866 | 240 | 400 | 456 | 400 | 458 | 400 | 407 | 635 | 449 | 497 | 559 | 1200 |
| 2019 | 400 | 400 | 400 | 400 | 151 | 400 | 400 | 202 | 400 | 400 | 400 | 400 | 400 | 400 | 210 | 400 |

## Pourquoi ce choix
1. **Aucune tuile n'est partagée entre deux ensembles.**
2. **Toutes les classes sont présentes dans les quatre ensembles**, avec au moins 87 échantillons en validation et en test. Nous avons parcouru tous les découpages possibles (3 tuiles de test, 3 de validation, 9 d'entraînement) et gardé celui qui maximise l'effectif de la classe la plus rare. La classe 7 est la plus contraignante : 1 472 séries au total, présentes dans 6 tuiles seulement.
3. **La tuile 33UVP existe en 2017 et en 2019, au même endroit.** Si elle servait à l'entraînement, le test sur l'année suivante serait biaisé, car le modèle aurait déjà vu les mêmes parcelles. Nous la mettons donc dans le test, avec sa version 2019 : elle n'intervient ni dans l'entraînement ni dans le choix des hyperparamètres.
4. L'ensemble d'entraînement garde au moins 55 % des échantillons de chaque classe.

## Limites à mentionner dans le rapport
- Les effectifs sont ceux du sous-échantillon (au plus 400 par tuile et par classe). Les classes sont bien plus déséquilibrées dans le jeu complet (de 1 472 séries pour la classe 7 à 283 263 pour la classe 1).
- Les classes 4, 7 et 14 ont peu d'exemples en test (240, 400 et 559) et en validation (214, 90 et 87) : leurs F1 seront plus bruités.
- Un découpage unique est fixé. Si le temps le permet, une validation croisée par tuile renforcerait les conclusions.
