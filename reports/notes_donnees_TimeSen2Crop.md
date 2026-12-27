# Notes sur TimeSen2Crop (format réel des données)

Sources : description officielle du jeu (rslab.disi.unitn.it), page Zenodo et article de Weikmann, Paris, Bruzzone (2021).

## Organisation des fichiers
- Un dossier par tuile Sentinel-2 : 15 tuiles pour l'année agronomique sept. 2017 – août 2018, plus une tuile pour sept. 2018 – août 2019.
- Dans chaque tuile, un sous-dossier par culture (16 classes).
- Chaque échantillon est un fichier CSV (`0.csv`, `1.csv`, …).
- Chaque tuile contient un `dates.csv` avec les dates d'acquisition, de la plus ancienne à la plus récente.
- Pour chaque date, l'état du pixel est codé : clair (0), nuage (1), ombre (2), neige (3).

## Conséquences pour notre code
1. **Les dates sont irrégulières et diffèrent d'une tuile à l'autre.** Il faut donc des longueurs de séries variables (`pad_collate`) et un encodage des dates réelles, ce qui correspond à notre méthode.
2. **Le masque nuage se construit directement** : `cloud_mask = (état != 0)`.
3. **Les classes sont très déséquilibrées et inégalement réparties entre les tuiles** (voir le tableau 1 de la description). Le découpage par tuile doit en tenir compte, et nous utiliserons le macro-F1.
4. **La tuile 2019** sert au test sur l'année suivante.

## Version alternative (MONSTER)
Le benchmark MONSTER propose une version prétraitée sur Hugging Face (`monster-monash/TimeSen2Crop`) : séries interpolées au jour près (365 pas), 9 canaux spectraux, 15 classes (sans « autres cultures »), 1 135 511 séries, découpage en plis par tuile.
Avantage : chargement simple en tableaux. Inconvénient : l'interpolation efface les dates réelles et le masque nuage, donc elle ne convient pas à notre méthode. Elle peut servir de baseline rapide ou de comparaison avec MONSTER.

## À vérifier une fois les données téléchargées
- Le nombre exact de bandes spectrales et leur ordre dans les CSV.
- Le format exact des lignes (une ligne par date ? bandes en colonnes ?).
- Le nombre de dates par tuile.

## Confirmé par la description officielle du jeu (TimeSen2Crop_Description.pdf, avril 2021)
- **Ordre des bandes** (colonnes des CSV) : B2 (bleu), B3 (vert), B4 (rouge), B5, B6, B7 et B8A (red edge), B11 et B12 (infrarouge à ondes courtes), puis l'état du pixel. L'hypothèse du notebook (rouge en 3e position, proche infrarouge B8A en 7e) est donc exacte : `ROUGE, PIR = 2, 6`.
- **Classes** (numéro de dossier) : 0 légumineuses, 1 prairies, 2 maïs, 3 pomme de terre, 4 tournesol, 5 soja, 6 orge d'hiver, 7 carvi d'hiver, 8 seigle, 9 colza, 10 betterave, 11 céréales de printemps, 12 blé d'hiver, 13 triticale d'hiver, 14 plantations permanentes, 15 autres cultures. Les 256 effectifs classe × tuile du tableau de la description correspondent exactement à ceux relevés à la construction du sous-échantillon.
- Les bandes B1 à B9 des en-têtes de CSV sont des numéros de colonne, pas des bandes Sentinel-2.
