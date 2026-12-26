"""Test de McNemar (exact) entre deux expériences, graine par graine.

  python -m src.evaluation.comparaison --a Experience_Transformer_Temporel --b Experience_Baseline_TempCNN
"""
import argparse
import glob
import os

import numpy as np
from scipy.stats import binomtest


def mcnemar(y_true, pred_a, pred_b):
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--ensemble", default="test", choices=["val", "test", "test_annee_suivante"])
    ar = ap.parse_args()
    print(f"McNemar exact sur « {ar.ensemble} » : A = {ar.a} | B = {ar.b} (seuil 0,05)")
    print("b = A juste et B faux ; c = A faux et B juste")
    for fa in sorted(glob.glob(os.path.join("results", ar.a, "seed_*", "predictions.npz"))):
        graine = os.path.basename(os.path.dirname(fa))
        fb = os.path.join("results", ar.b, graine, "predictions.npz")
        if not os.path.exists(fb):
            continue
        za, zb = np.load(fa), np.load(fb)
        y = za[f"{ar.ensemble}_y_true"]
        assert (y == zb[f"{ar.ensemble}_y_true"]).all(), "Les deux expériences n'ont pas évalué les mêmes séries"
        b, c, p = mcnemar(y, za[f"{ar.ensemble}_y_pred"], zb[f"{ar.ensemble}_y_pred"])
        print(f"  {graine}: b={b} c={c} p={p:.4g} -> {'différence significative' if p < 0.05 else 'pas de différence significative'}")


if __name__ == "__main__":
    main()
