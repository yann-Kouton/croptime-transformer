"""Vérification de l'attention par occlusion : retirer les dates les plus regardées coûte-t-il plus que retirer des dates au hasard ?

  python -m src.evaluation.occlusion --exp Experience_Transformer_Temporel --seed 0
Si l'attention reflète ce que le modèle utilise, la perte de macro-F1 doit être plus forte en retirant les dates
les plus importantes (selon l'attention rollout) qu'en retirant le même nombre de dates au hasard.
"""
import argparse
import json
from argparse import Namespace

import numpy as np
import yaml

from src.data.preparation import charger_jeu, stats_normalisation, tenseurs
from src.evaluation.attention import importance_dates
from src.evaluation.metrics import evaluer

FRACTIONS = [0.1, 0.2, 0.3]
ENSEMBLES = ["test", "test_annee_suivante"]


def retirer(t, masque_retrait):
    sortie = dict(t)
    clair = ~t["cloud"] & ~masque_retrait
    sortie["x"] = (t["x"] * clair[..., None]).astype(np.float32)
    sortie["cloud"] = ~clair
    return sortie


def main():
    import torch
    from src.train import construire_modele, predire

    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="Experience_Transformer_Temporel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--repetitions", type=int, default=3)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jeu = charger_jeu(cfg["data"]["npz"], cfg["data"]["split_csv"])
    stats = stats_normalisation(jeu)
    n_classes = len(jeu["classes"])
    arg = yaml.safe_load(open(f"results/{a.exp}/config_utilisee.yaml"))["arguments"]
    assert arg["model"] == "transformer_temporel"
    res = {}
    for e in ENSEMBLES:
        t = tenseurs(jeu, e, stats)
        modele = construire_modele(Namespace(model=arg["model"], sans_dates=arg.get("sans_dates", False),
                                             sans_masque=arg.get("sans_masque", False)), cfg, t["x"].shape[1], n_classes, t["x"].shape[2]).to(device)
        modele.load_state_dict(torch.load(f"results/{a.exp}/seed_{a.seed}/model.pt", map_location=device)); modele.eval()
        rel = np.zeros(t["x"].shape[:2], np.float32)
        with torch.no_grad():
            for i in range(0, len(t["y"]), 512):
                r, _ = importance_dates(modele, *(torch.from_numpy(t[k][i:i + 512]).to(device) for k in ("x", "doy", "cloud", "pad")), torch)
                rel[i:i + 512] = r.cpu().numpy()
        clair = ~t["cloud"]
        n_clair = clair.sum(1)
        base = evaluer(t["y"], predire(modele, t, torch, device), n_classes)["macro_f1"]
        res[e] = {"base": base}
        for f in FRACTIONS:
            m = np.maximum(1, np.minimum(n_clair - 1, np.ceil(f * n_clair))).astype(int)   # au moins une date conservée
            top = np.zeros_like(clair)
            for i in range(len(m)):
                v = np.where(clair[i])[0]
                top[i, v[np.argsort(-rel[i, v])[:m[i]]]] = True
            f1_top = evaluer(t["y"], predire(modele, retirer(t, top), torch, device), n_classes)["macro_f1"]
            f1_alea = []
            for r in range(a.repetitions):
                rng = np.random.default_rng(100 * r + int(f * 100))
                al = np.zeros_like(clair)
                for i in range(len(m)):
                    v = np.where(clair[i])[0]
                    al[i, rng.choice(v, m[i], replace=False)] = True
                f1_alea.append(evaluer(t["y"], predire(modele, retirer(t, al), torch, device), n_classes)["macro_f1"])
            res[e][str(f)] = {"plus_regardees": f1_top, "au_hasard": float(np.mean(f1_alea))}
        print(f"{e} (macro-F1 sans retrait : {base:.3f})")
        for f in FRACTIONS:
            r = res[e][str(f)]
            print(f"  {int(f*100)} % des dates retirées : les plus regardées -> {r['plus_regardees']:.3f} | au hasard -> {r['au_hasard']:.3f}")
    json.dump(res, open("results/Occlusion_attention.json", "w"), indent=1)
    lignes = ["| ensemble | sans retrait | part retirée | les plus regardées | au hasard |", "|---|---|---|---|---|"]
    for e in ENSEMBLES:
        for f in FRACTIONS:
            r = res[e][str(f)]
            lignes.append(f"| {e} | {res[e]['base']:.3f} | {int(f*100)} % | {r['plus_regardees']:.3f} | {r['au_hasard']:.3f} |")
    open("results/Tableau_occlusion.md", "w").write("\n".join(lignes) + "\n")


if __name__ == "__main__":
    main()
