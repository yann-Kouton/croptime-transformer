"""Démonstration pour la soutenance : classer des séries JAMAIS VUES, lues directement dans les données brutes.

  python demo.py --tuile 2019_33UVP --n 8
Les tuiles de test (32TNT, 32TPT, 33UVP, 2019_33UVP) n'ont servi ni à l'entraînement ni au choix du modèle.
Le script tire des séries au hasard dans ces tuiles, les classe avec le meilleur modèle (models/best) et montre,
pour chacune : la culture réelle, la culture prédite, la confiance et les périodes les plus regardées par le modèle.
"""
import argparse
import os
import random
from argparse import Namespace

import numpy as np
import yaml

from src.data.preparation import NOMS_CLASSES, charger_jeu, stats_normalisation
from src.data.timesen2crop import lire_dates, lire_echantillon
from src.evaluation.attention import importance_dates, libelle_bin, LARGEUR, N_BINS


def main():
    import torch
    from src.train import construire_modele

    ap = argparse.ArgumentParser()
    ap.add_argument("--tuile", default="2019_33UVP", help="tuile de test dans data/raw/TimeSen2Crop")
    ap.add_argument("--racine", default="data/raw/TimeSen2Crop")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--poids", default="models/best/Transformer_Temporel_graine0.pt")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    jeu = charger_jeu(cfg["data"]["npz"], cfg["data"]["split_csv"])   # uniquement pour la normalisation (statistiques du train)
    mean, std = stats_normalisation(jeu)
    dossier = os.path.join(a.racine, a.tuile)
    jours = lire_dates(open(os.path.join(dossier, "dates.csv"), "rb").read()).astype(np.float32)
    annee = 2018 if a.tuile.startswith("2019") else 2017
    doy = jours - 365.0 * (annee - 2017)

    rng = random.Random(a.graine)
    classes = sorted(d for d in os.listdir(dossier) if d.isdigit())
    choix = []
    for _ in range(a.n):
        c = rng.choice(classes)
        f = rng.choice(os.listdir(os.path.join(dossier, c)))
        choix.append((int(c), os.path.join(dossier, c, f)))
    X, F = zip(*[lire_echantillon(open(p, "rb").read()) for _, p in choix])
    x_brut, flag = np.stack(X).astype(np.float32), np.stack(F)
    clair = flag == 0
    x = (x_brut - mean) / std * clair[..., None]
    n, T = len(choix), x.shape[1]

    device = torch.device("cpu")
    modele = construire_modele(Namespace(model="transformer_temporel", sans_dates=False, sans_masque=False), cfg,
                               T, len(NOMS_CLASSES), x.shape[2]).to(device)
    modele.load_state_dict(torch.load(a.poids, map_location=device)); modele.eval()
    tx = torch.from_numpy(x.astype(np.float32))
    td = torch.from_numpy(np.tile(doy, (n, 1)).astype(np.float32))
    tc, tp = torch.from_numpy(~clair), torch.zeros(n, T, dtype=torch.bool)
    with torch.no_grad():
        rel, logits = importance_dates(modele, tx, td, tc, tp, torch)
    proba = torch.softmax(logits, 1).numpy(); rel = rel.numpy()
    pred = proba.argmax(1)

    print(f"Tuile {a.tuile} : {n} séries jamais vues ({clair.mean():.0%} des dates claires en moyenne)\n")
    print(f"{'réel':26s} {'prédit':26s} {'confiance':>9s}  période la plus regardée")
    juste = 0
    for k, (c, _) in enumerate(choix):
        b = np.minimum((doy // LARGEUR).astype(int), N_BINS - 1)
        poids_bin = np.zeros(N_BINS); np.add.at(poids_bin, b[clair[k]], rel[k][clair[k]])
        top = int(poids_bin.argmax()); juste += int(pred[k] == c)
        print(f"{NOMS_CLASSES[c]:26s} {NOMS_CLASSES[pred[k]]:26s} {proba[k, pred[k]]:9.0%}  {libelle_bin(top)}  {'✓' if pred[k] == c else '✗'}")
    print(f"\n{juste} séries sur {n} correctement classées.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = min(4, n); lignes = (n + cols - 1) // cols
    fig, axs = plt.subplots(lignes, cols, figsize=(4.2 * cols, 3.2 * lignes), squeeze=False, sharey=True)
    ndvi = (x_brut[..., 6] - x_brut[..., 2]) / (x_brut[..., 6] + x_brut[..., 2] + 1e-6)
    for k, ax in enumerate(axs.ravel()):
        if k >= n:
            ax.axis("off"); continue
        c = choix[k][0]; ok = pred[k] == c
        ax.plot(doy, ndvi[k], color="lightgrey", lw=1)
        ax.scatter(doy[clair[k]], ndvi[k][clair[k]], c=rel[k][clair[k]], cmap="viridis", s=30, vmin=0, vmax=2.5, zorder=3)
        ax.set_title(f"réel : {NOMS_CLASSES[c]}\nprédit : {NOMS_CLASSES[pred[k]]} ({proba[k, pred[k]]:.0%})", fontsize=8,
                     color="green" if ok else "red")
        ax.set_xlabel("jour de l'année agronomique", fontsize=7)
    axs[0, 0].set_ylabel("indice de végétation (NDVI)")
    plt.suptitle(f"Séries jamais vues, tuile {a.tuile} (couleur des points : attention du modèle)", fontsize=10)
    plt.tight_layout(); os.makedirs("results/figures", exist_ok=True)
    sortie = f"results/figures/Demo_{a.tuile}.png"
    plt.savefig(sortie, dpi=140); print("Figure :", sortie)


if __name__ == "__main__":
    main()
