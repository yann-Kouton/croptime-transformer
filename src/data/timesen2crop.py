"""Lecture de TimeSen2Crop et chargeur au format commun du projet.

Format brut (vérifié sur un échantillon) :
  - <tuile>/<culture>/<id>.csv : colonnes B1..B9 puis Flag, une ligne par date
  - <tuile>/dates.csv : colonne acquisition_date (AAAAMMJJ)
Flag : 0 = clair, 1 = nuage, 2 = ombre, 3 = neige.
"""
from datetime import datetime
import io

import numpy as np
import pandas as pd

DATE_REF = datetime(2017, 9, 1)
BANDES = [f"B{i}" for i in range(1, 10)]


def lire_dates(contenu: bytes) -> np.ndarray:
    """dates.csv -> jours écoulés depuis le 1er septembre 2017, forme (T,)."""
    d = pd.read_csv(io.BytesIO(contenu))["acquisition_date"].astype(str)
    return np.array([(datetime.strptime(s, "%Y%m%d") - DATE_REF).days for s in d], dtype=np.int16)


def lire_echantillon(contenu: bytes):
    """CSV d'un pixel -> (x (T, 9) uint16, flag (T,) uint8)."""
    d = pd.read_csv(io.BytesIO(contenu))
    return d[BANDES].to_numpy(dtype=np.uint16), d["Flag"].to_numpy(dtype=np.uint8)


class TimeSen2CropDataset:
    """Chargeur sur le fichier .npz produit par build_dataset.py.

    Renvoie par échantillon : x (T, 9), days (T,), cloud_mask (T,) [True = date à ignorer,
    y compris le remplissage], y (entier). La normalisation utilise la moyenne et l'écart-type
    du train uniquement : passer `stats` calculées avec `calculer_stats(indices_train)`.
    """

    def __init__(self, chemin_npz, indices=None, stats=None):
        z = np.load(chemin_npz, allow_pickle=True)
        self.x, self.days, self.mask, self.y = z["x"], z["days"], z["mask"], z["y"]
        self.tuiles, self.classes = z["tuile"], list(z["classes"])
        self.indices = np.arange(len(self.y)) if indices is None else np.asarray(indices)
        self.stats = stats

    def __len__(self):
        return len(self.indices)

    def calculer_stats(self, indices_train):
        """Moyenne et écart-type par bande, sur les dates valides du train seulement."""
        x = self.x[indices_train].astype(np.float32)
        valide = ~self.mask[indices_train]
        v = x[valide]
        return v.mean(0), v.std(0) + 1e-6

    def __getitem__(self, i):
        j = self.indices[i]
        x = self.x[j].astype(np.float32)
        if self.stats is not None:
            x = (x - self.stats[0]) / self.stats[1]
        return {"x": x, "days": self.days[j].astype(np.float32),
                "cloud_mask": self.mask[j], "y": int(self.y[j])}
