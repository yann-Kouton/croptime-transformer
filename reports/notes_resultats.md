# Résultats des expériences (3 graines, moyenne ± écart-type)

Matériel : GPU Tesla T4 sur Google Colab (le Random Forest tourne sur le processeur de Colab). Découpage par tuile de `data/splits/split_tuiles.csv`, 30 époques pour tous les modèles profonds, meilleure époque choisie sur le macro-F1 de validation. Tableau complet : `results/Tableau_resultats.md`.

| Modèle | macro-F1 val | macro-F1 test | exactitude équilibrée test | kappa test | macro-F1 test 2019 |
|---|---|---|---|---|---|
| Random Forest | 0,622 ± 0,005 | 0,668 ± 0,002 | 0,677 | 0,653 | 0,617 ± 0,001 |
| TempCNN | 0,799 ± 0,004 | 0,791 ± 0,007 | 0,795 | 0,745 | 0,776 ± 0,015 |
| LSTM | 0,783 ± 0,003 | 0,814 ± 0,003 | 0,814 | 0,783 | 0,783 ± 0,015 |
| Transformer standard | 0,832 ± 0,005 | 0,820 ± 0,010 | 0,825 | 0,777 | 0,796 ± 0,014 |
| **Transformer temporel (méthode proposée)** | **0,852 ± 0,005** | **0,841 ± 0,003** | **0,840** | **0,800** | **0,812 ± 0,002** |
| Ablation : sans masque des nuages | 0,832 ± 0,008 | 0,822 ± 0,014 | 0,825 | 0,788 | 0,774 ± 0,018 |
| Ablation : sans dates réelles | 0,813 ± 0,009 | 0,815 ± 0,006 | 0,818 | 0,785 | 0,775 ± 0,003 |
| Ablation : sans dates ni masque | 0,811 ± 0,005 | 0,815 ± 0,007 | 0,819 | 0,789 | 0,785 ± 0,005 |

## Ce que nous observons
1. **Le Transformer temporel est le meilleur modèle sur les trois ensembles**, mais l'écart avec le Transformer standard est modeste : +2,1 points de macro-F1 en test et +1,6 point sur l'année suivante.
2. **Les deux composants comptent, les dates davantage.** Retirer les dates réelles coûte 2,6 points en test, retirer le masque 1,9 point. Sans les dates, le masque n'apporte plus rien (0,815 dans les deux cas).
3. **Le test sur l'année suivante baisse pour tous les modèles** (de 1,5 à 3,1 points sauf le Random Forest), mais le Transformer temporel reste le meilleur (0,812). Le masque compte surtout là : sans lui, 0,774.
4. **Le Random Forest est nettement derrière** (0,668), ce qui confirme l'intérêt de modéliser la séquence plutôt que des dates interpolées.
5. **La validation est plus favorable que le test**, car nous y choisissons la meilleure époque : les scores de test sont ceux à retenir.

## Tests de McNemar (exact, séries appariées, graine par graine, seuil 0,05)
Nombre de graines (sur 3) pour lesquelles le Transformer temporel est significativement différent :

| Comparé à | Test | Test année suivante |
|---|---|---|
| Transformer standard | 3 / 3 (p entre 0,035 et 1e-14) | 1 / 3 |
| LSTM | 3 / 3 | 3 / 3 |
| TempCNN | 3 / 3 | 3 / 3 |
| Random Forest | 3 / 3 | 3 / 3 |
| Sans masque | 1 / 3 | 3 / 3 |
| Sans dates | 3 / 3 | 3 / 3 |

Prudence : le test de McNemar suppose des séries indépendantes, alors que des pixels voisins d'une même tuile se ressemblent. Les p-valeurs sont donc **optimistes**. L'écart avec le Transformer standard est le plus fragile : il n'est établi qu'en test, pas sur l'année suivante.

## F1 par classe (moyenne des 3 graines)
Les classes 1, 14 et 15 sont les plus difficiles, et ce sont précisément les trois classes à couverture végétale quasi permanente repérées dans l'analyse exploratoire.

| Classe | 1 | 14 | 15 |
|---|---|---|---|
| F1 test, Transformer temporel | 0,743 | 0,600 | 0,500 |
| F1 test, Transformer standard | 0,697 | 0,771 | 0,331 |
| F1 test 2019, Transformer temporel | 0,677 | 0,644 | 0,193 |

Principales confusions du Transformer temporel : 15 vers 1 (35 % des séries de la classe 15 en test, **76 % sur l'année suivante**), 14 vers 15 (39 %) et 14 vers 1 (15 %). Le gain moyen cache des compromis : le Transformer standard fait mieux sur la classe 14 (0,771 contre 0,600) et sur la classe 4 (0,883 contre 0,803). L'ablation sans masque s'effondre sur la classe 14 (0,432).
Ces scores par classe sont à lire avec la réserve de `notes_decoupage.md` : plusieurs classes de test viennent d'une seule tuile.

## Coût de calcul (une graine, T4 pour les modèles profonds)
| Modèle | Paramètres | FLOPs par série | Entraînement | Inférence (1 000 séries) |
|---|---|---|---|---|
| Random Forest | 4 919 972 nœuds | non applicable | 186 s (processeur) | 0,063 s |
| TempCNN | 672 208 | 4,6 M | 24,5 s | 0,004 s |
| LSTM | 205 840 | 15,3 M | 51,7 s | 0,015 s |
| Transformer standard | 598 288 | 47,1 M | 142 s | 0,024 s |
| Transformer temporel | 598 160 | 47,1 M | 141 s | 0,024 s |

Le Transformer temporel coûte autant que le Transformer standard : l'encodage des dates et le masque n'ajoutent ni paramètres significatifs ni calcul. Il est en revanche 10 fois plus lourd en FLOPs que le TempCNN.

## Limites
- Trois graines seulement, et un découpage unique.
- Les classes 1, 14 et 15 se confondent : une analyse d'erreurs plus fine (profils moyens des séries mal classées) est à faire.
- Les 30 époques ne sont pas ajustées par modèle : les écarts de quelques points entre baselines profondes sont à nuancer.
- La fusion spectre–indices et l'explicabilité par les poids d'attention ne sont pas encore faites.

## Fusion et occlusion (ajout)
- **Fusion spectre–indices** (NDVI, NDRE, NDWI de Gao) : aucune des trois variantes ne dépasse le Transformer temporel sur réflectances seules en test (précoce 0,834, intermédiaire 0,834, tardive 0,836 contre 0,841). Sur l'année suivante, la tardive fait 0,819 ± 0,013 contre 0,812 ± 0,002 : écart non établi. Les indices dégradent la classe 14 (−7 à −15 points) et n'aident pas les classes 1 et 15. Coût : précoce ≈ identique, intermédiaire +28 % de paramètres, tardive ×2 en FLOPs et en temps.
- **Occlusion** (graine 0) : retirer 30 % des dates les plus regardées fait passer le macro-F1 de 0,844 à 0,592 en test, contre 0,793 en retirant des dates au hasard ; sur 2019, de 0,813 à 0,653 contre 0,766. L'attention désigne bien des dates dont le modèle dépend.
- Correction : le Transformer temporel n'est « le meilleur » que parmi les baselines et ablations ; la fusion tardive le dépasse de 0,7 point sur 2019, dans la dispersion entre graines.

## Presto et pondération (ajout)
- **Presto pré-entraîné** : 0,802 (val), 0,801 ± 0,008 (test), 0,765 ± 0,003 (2019) ; sans pré-entraînement : 0,688 et 0,630. Le pré-entraînement apporte +11,3 et +13,5 points (McNemar significatif, 3 graines sur 3), mais Presto reste 4,0 et 4,7 points sous le Transformer temporel (significatif, 3 graines sur 3). Adaptation : composites mensuels interpolés, B8 masquée, NDVI avec B8A, flux S1/ERA5/SRTM masqués. Exclu de la robustesse.
- **Sans pondération des classes** : 0,818 en test (−2,3 points), 0,808 sur 2019 (−0,4, dans la dispersion) ; la classe 14 perd 19 points de F1.
