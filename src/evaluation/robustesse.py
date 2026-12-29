"""Robustesse aux nuages : perte de macro-F1 quand on retire des dates claires au hasard (nuages simulés).

  python -m src.evaluation.robustesse
Utilise les poids `model.pt` de chaque graine (le Random Forest n'en a pas : il est exclu).
Écrit results/Robustesse_dates.json, results/Tableau_robustesse.md et results/figures/Figure_robustesse_dates.png.
"""
import argparse
import glob
import json
import os
from argparse import Namespace

import numpy as np
import yaml

from src.data.preparation import charger_jeu, stats_normalisation, tenseurs
from src.evaluation.metrics import evaluer

FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.5]
ENSEMBLES = ["test", "test_annee_suivante"]


def degrader(t, fraction, rng):
    """Retire au hasard une fraction des dates claires (mises à zéro et marquées non claires).
    Au moins une date claire est toujours conservée par série."""
    clair = ~t["cloud"]
    retirer = (rng.random(clair.shape) < fraction) & clair
    for i in np.where(~(clair & ~retirer).any(1))[0]:
        retirer[i, rng.choice(np.where(clair[i])[0])] = False
    clair = clair & ~retirer
    sortie = dict(t)
    sortie["x"] = (t["x"] * clair[..., None]).astype(np.float32)
    sortie["cloud"] = ~clair
    if "ind" in t:
        sortie["ind"] = (t["ind"] * clair[..., None]).astype(np.float32)
    return sortie


def ecrire_sorties(res):
    """Tableau Markdown et figure à partir des résultats."""

    lignes = ["| Expérience | ensemble | " + " | ".join(f"{int(f*100)} % retirées" for f in FRACTIONS) + " | perte à 30 % | perte à 50 % |",
              "|---|---|" + "---|" * (len(FRACTIONS) + 2)]
    for exp, r in res.items():
        for e in ENSEMBLES:
            m = [r[e][str(f)]["moyenne"] for f in FRACTIONS]
            lignes.append(f"| {exp} | {e} | " + " | ".join(f"{v:.3f}" for v in m)
                          + f" | {100*(m[0]-m[3]):.1f} pts | {100*(m[0]-m[4]):.1f} pts |")
    open("results/Tableau_robustesse.md", "w").write("\n".join(lignes) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results/figures", exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, e, titre in zip(axs, ENSEMBLES, ["Test", "Test année suivante (2019)"]):
        for exp, r in res.items():
            ax.errorbar([100 * f for f in FRACTIONS], [r[e][str(f)]["moyenne"] for f in FRACTIONS],
                        yerr=[r[e][str(f)]["ecart_type"] for f in FRACTIONS], marker="o", capsize=2,
                        label=exp.replace("Experience_", "").replace("_", " "), lw=2.4 if "Transformer_Temporel" == exp.replace("Experience_", "") else 1.3)
        ax.set_xlabel("part des dates claires retirées (%)"); ax.set_title(titre); ax.grid(alpha=0.3)
    axs[0].set_ylabel("macro-F1 (moyenne ± écart-type, graines)"); axs[1].legend(fontsize=7, loc="lower left")
    plt.tight_layout(); plt.savefig("results/figures/Figure_robustesse_dates.png", dpi=140); plt.close()
    print("\n".join(lignes))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--experiences", nargs="*")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--depuis-json", action="store_true", help="refaire seulement le tableau et la figure à partir du JSON")
    a = ap.parse_args()
    if a.depuis_json:
        ecrire_sorties({k: v for k, v in json.load(open("results/Robustesse_dates.json")).items() if not k.endswith("_essai")})
        return
    import torch
    from src.train import construire_modele, predire, tenseurs_modele
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    jeu = charger_jeu(cfg["data"]["npz"], cfg["data"]["split_csv"])
    stats = stats_normalisation(jeu)
    n_classes = len(jeu["classes"])
    exps = a.experiences or sorted(os.path.basename(d) for d in glob.glob("results/Experience_*")
                                   if glob.glob(f"{d}/seed_*/model.pt") and not d.endswith("_essai") and "Presto" not in d)   # Presto : entrées mensuelles, hors périmètre
    res = {}
    for exp in exps:
        arg = yaml.safe_load(open(f"results/{exp}/config_utilisee.yaml"))["arguments"]
        ns = Namespace(model=arg["model"], sans_dates=arg.get("sans_dates", False), sans_masque=arg.get("sans_masque", False))
        T = tenseurs_modele(arg["model"], jeu, stats)
        n_dates, n_bandes = T["test"]["x"].shape[1], T["test"]["x"].shape[2]
        n_ind = T["test"]["ind"].shape[2] if "ind" in T["test"] else 0
        par_graine = {e: {f: [] for f in FRACTIONS} for e in ENSEMBLES}
        for fm in sorted(glob.glob(f"results/{exp}/seed_*/model.pt")):
            modele = construire_modele(ns, cfg, n_dates, n_classes, n_bandes, n_ind).to(device)
            modele.load_state_dict(torch.load(fm, map_location=device))
            for e in ENSEMBLES:
                for f in FRACTIONS:
                    scores = []
                    for r in range(1 if f == 0 else a.repetitions):
                        t = T[e] if f == 0 else degrader(T[e], f, np.random.default_rng(1000 * r + int(f * 100)))
                        scores.append(evaluer(T[e]["y"], predire(modele, t, torch, device), n_classes)["macro_f1"])
                    par_graine[e][f].append(float(np.mean(scores)))
        res[exp] = {e: {str(f): {"moyenne": float(np.mean(v)), "ecart_type": float(np.std(v))} for f, v in par_graine[e].items()}
                    for e in ENSEMBLES}
        print(f"{exp}: " + " | ".join(f"{int(f*100)} % -> {res[exp]['test'][str(f)]['moyenne']:.3f}" for f in FRACTIONS), flush=True)
    json.dump(res, open("results/Robustesse_dates.json", "w"), indent=1)
    ecrire_sorties(res)

if __name__ == "__main__":
    main()
