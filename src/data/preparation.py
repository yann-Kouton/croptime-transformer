"""Préparation commune à tous les modèles : filtrage, normalisation, découpage par tuile."""
import numpy as np

from src.data.split import indices_par_ensemble

ENSEMBLES = ["train", "val", "test", "test_annee_suivante"]
NOMS_CLASSES = ["légumineuses", "prairies", "maïs", "pomme de terre", "tournesol", "soja", "orge d'hiver", "carvi d'hiver",
                "seigle", "colza", "betterave", "céréales de printemps", "blé d'hiver", "triticale d'hiver",
                "plantations permanentes", "autres cultures"]   # description officielle de TimeSen2Crop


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


def indices_spectraux(x):
    """Trois indices par date à partir des réflectances brutes (colonnes B2, B3, B4, B5, B6, B7, B8A, B11, B12).

    NDVI = (B8A - B4) / (B8A + B4) ; NDRE = (B8A - B5) / (B8A + B5) ;
    NDWI (Gao, teneur en eau de la végétation) = (B8A - B11) / (B8A + B11). Valeurs dans [-1, 1].
    """
    x = x.astype(np.float32)

    def nd(a, b):
        return (a - b) / (a + b + 1e-6)
    return np.stack([nd(x[..., 6], x[..., 2]), nd(x[..., 6], x[..., 3]), nd(x[..., 6], x[..., 7])], -1)


def stats_indices(jeu):
    """Moyenne et écart-type de chaque indice, sur les dates claires du train uniquement."""
    i = jeu["indices"]["train"]
    v = indices_spectraux(jeu["x"][i])[jeu["clair"][i]]
    return v.mean(0), v.std(0) + 1e-6


def tenseurs(jeu, ensemble, stats, max_echantillons=None, stats_ind=None):
    """Tableaux numpy d'un ensemble. Les dates non claires et le remplissage sont mis à zéro.
    Avec `stats_ind`, la clé « ind » contient les trois indices normalisés (flux pour la fusion)."""
    idx = jeu["indices"][ensemble]
    if max_echantillons and len(idx) > max_echantillons:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_echantillons, replace=False))
    clair = jeu["clair"][idx]
    x = (jeu["x"][idx].astype(np.float32) - stats[0]) / stats[1] * clair[..., None]
    sortie = {"x": x.astype(np.float32), "doy": jeu["doy"][idx], "cloud": ~clair,
              "pad": ~jeu["reel"][idx], "y": jeu["y"][idx], "idx": idx}
    if stats_ind is not None:
        ind = (indices_spectraux(jeu["x"][idx]) - stats_ind[0]) / stats_ind[1] * clair[..., None]
        sortie["ind"] = ind.astype(np.float32)
    return sortie
