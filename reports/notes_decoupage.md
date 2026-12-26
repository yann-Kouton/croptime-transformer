# Découpage par tuile

Fichier : `data/splits/split_tuiles.csv`, identique pour tous les modèles (règle « pas de fuite »). Effectifs relevés sur le sous-échantillon construit par `build_dataset` (au plus 400 séries par tuile et par classe, graine 0).

| Ensemble | Tuiles | Échantillons retenus |
|---|---|---|
| train | 33TUM, 33TUN, 33TVM, 33TVN, 33TWN, 33TXN, 33UWP, 33UWQ, 33UXP | 42 262 |
| val | 32TQT, 33TWM, 33UUP | 10 977 |
| test | 32TNT, 32TPT, 33UVP | 9 768 |
| test_annee_suivante | 2019_33UVP | 5 763 |

Effectifs retenus par classe :

| Classe | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 1994 | 3600 | 3600 | 2741 | 2116 | 2555 | 3163 | 603 | 2889 | 2035 | 2071 | 3487 | 2993 | 3288 | 2074 | 3053 |
| val | 514 | 1200 | 1200 | 546 | 157 | 807 | 876 | 90 | 527 | 496 | 408 | 800 | 867 | 864 | 425 | 1200 |
| test | 401 | 1200 | 1200 | 866 | 240 | 400 | 456 | 400 | 458 | 400 | 407 | 635 | 449 | 497 | 559 | 1200 |
| 2019 | 400 | 400 | 400 | 400 | 151 | 400 | 400 | 202 | 400 | 400 | 400 | 400 | 400 | 400 | 210 | 400 |

## Pourquoi ce choix
1. **Aucune tuile n'est partagée entre deux ensembles.**
2. **Toutes les classes sont présentes dans les quatre ensembles**, avec au moins 90 échantillons en validation (classe 7) et 240 en test (classe 4). Nous avons parcouru tous les découpages possibles (3 tuiles de test, 3 de validation, 9 d'entraînement) et gardé l'un des meilleurs pour l'effectif de la classe la plus rare. La classe 7 est la plus contraignante : 1 472 séries au total, présentes dans 6 tuiles seulement.
3. **La tuile 33UVP existe en 2017 et en 2019, au même endroit.** Si elle servait à l'entraînement, le test sur l'année suivante serait biaisé, car le modèle aurait déjà vu les mêmes parcelles. Nous la mettons donc dans le test, avec sa version 2019 : elle n'intervient ni dans l'entraînement ni dans le choix des hyperparamètres.
4. L'ensemble d'entraînement garde au moins 55 % des échantillons de chaque classe.

## Limites à mentionner dans le rapport
- **Plusieurs classes sont évaluées sur une seule tuile.** En test, les classes 0, 4, 5, 7, 9 et 10 viennent à 98 % ou plus de la seule tuile 33UVP, et les classes 6, 8 et 12 à 87 % ou plus. En validation, la classe 7 vient uniquement de 33UUP et la classe 14 à 94 % de 33TWM. Leurs scores par classe reflètent donc une zone géographique, pas la variabilité de toutes les tuiles.
- Les effectifs sont ceux du sous-échantillon. Les classes sont bien plus déséquilibrées dans le jeu complet (de 1 472 séries pour la classe 7 à 283 263 pour la classe 1).
- Les classes 4 (157 en validation) et 7 (90 en validation) ont les effectifs les plus faibles : leurs F1 seront plus bruités.
- Un découpage unique est fixé. Si le temps le permet, une validation croisée par tuile renforcerait les conclusions.
