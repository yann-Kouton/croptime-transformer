"""Préparation commune à tous les modèles : filtrage, normalisation, découpage par tuile."""
import numpy as np

from src.data.split import indices_par_ensemble

ENSEMBLES = ["train", "val", "test", "test_annee_suivante"]


def charger_jeu(chemin_npz, csv_split):
    """Charge le .npz, retire les séries sans aucune date claire et applique le découpage par tuile.

    `doy` = jour de l'année agronomique (0 à 365) : la tuile 2019 est décalée de 365 jours
    pour que les saisons coïncident avec celles de 2017-2018.
    """
    z = np.load(chemin_npz, allow_pickle=True)
    x, days, mask = z["x"], z["days"], z["mask"]
    y = z["y"].astype(np.int64)
    tuile, annee = z["tuile"].astype(str), z["annee"].astype(int)
    reel = days > 0
    clair = reel & ~mask
    garde = clair.any(1)
    x, days, reel, clair, y, tuile, annee = (a[garde] for a in (x, days, reel, clair, y, tuile, annee))
    doy = (days.astype(np.float32) - 365.0 * (annee - 2017)[:, None]) * reel
    return {"x": x, "doy": doy.astype(np.float32), "reel": reel, "clair": clair, "y": y, "tuile": tuile,
            "classes": [str(c) for c in z["classes"]], "n_retires": int((~garde).sum()),
            "indices": indices_par_ensemble(tuile, csv_split)}


def stats_normalisation(jeu):
    """Moyenne et écart-type par bande, calculés sur les dates claires du train uniquement."""
    i = jeu["indices"]["train"]
    v = jeu["x"][i].astype(np.float32)[jeu["clair"][i]]
    return v.mean(0), v.std(0) + 1e-6


def tenseurs(jeu, ensemble, stats, max_echantillons=None):
    """Tableaux numpy d'un ensemble. Les dates non claires et le remplissage sont mis à zéro."""
    idx = jeu["indices"][ensemble]
    if max_echantillons and len(idx) > max_echantillons:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_echantillons, replace=False))
    clair = jeu["clair"][idx]
    x = (jeu["x"][idx].astype(np.float32) - stats[0]) / stats[1] * clair[..., None]
    return {"x": x.astype(np.float32), "doy": jeu["doy"][idx], "cloud": ~clair,
            "pad": ~jeu["reel"][idx], "y": jeu["y"][idx], "idx": idx}
