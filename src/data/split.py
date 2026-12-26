"""Découpage par tuile (sans fuite). Écrit un CSV d'identifiants, identique pour tous les modèles."""
import pandas as pd


def make_tile_split(tiles, train, val, test, out_csv):
    """tiles : liste des tuiles; train/val/test : listes de tuiles disjointes."""
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    rows = [(t, "train") for t in train] + [(t, "val") for t in val] + [(t, "test") for t in test]
    pd.DataFrame(rows, columns=["tuile", "ensemble"]).to_csv(out_csv, index=False)


def indices_par_ensemble(tuiles, csv_split="data/splits/split_tuiles.csv"):
    """tuiles : tableau des tuiles de chaque échantillon -> dict ensemble -> indices.

    Ensembles : train, val, test, test_annee_suivante. Même découpage pour tous les modèles.
    """
    import numpy as np
    table = pd.read_csv(csv_split).set_index("tuile")["ensemble"]
    ens = pd.Series(np.asarray(tuiles).astype(str)).map(table)
    if ens.isna().any():
        manquantes = sorted(set(np.asarray(tuiles).astype(str)[ens.isna().to_numpy()]))
        raise ValueError(f"Tuiles absentes du découpage : {manquantes}")
    return {e: np.where(ens.to_numpy() == e)[0] for e in ["train", "val", "test", "test_annee_suivante"]}
