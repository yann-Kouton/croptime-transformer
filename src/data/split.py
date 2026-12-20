"""Découpage par tuile (sans fuite). Écrit un CSV d'identifiants, identique pour tous les modèles."""
import pandas as pd


def make_tile_split(tiles, train, val, test, out_csv):
    """tiles : liste des tuiles; train/val/test : listes de tuiles disjointes."""
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    rows = [(t, "train") for t in train] + [(t, "val") for t in val] + [(t, "test") for t in test]
    pd.DataFrame(rows, columns=["tuile", "ensemble"]).to_csv(out_csv, index=False)
