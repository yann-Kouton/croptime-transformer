"""Explicabilité : quelles dates comptent pour chaque culture (attention rollout du Transformer temporel).

  python -m src.evaluation.attention --exp Experience_Transformer_Temporel --seed 0
Pour chaque série, l'importance d'une date est calculée par « attention rollout » (Abnar et Zuidema, 2020),
puis exprimée relativement à une attention uniforme (1 = autant que la moyenne des dates claires).
Les résultats sont regroupés par classe et par période de 15 jours de l'année agronomique (1er septembre).
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np
import yaml

from src.data.preparation import charger_jeu, stats_normalisation, tenseurs

N_BINS, LARGEUR = 25, 15
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def libelle_bin(b):
    d0 = datetime(2017, 9, 1) + timedelta(days=int(b) * LARGEUR)
    d1 = d0 + timedelta(days=LARGEUR - 1)
    return f"{d0.day} {MOIS[d0.month - 1]} – {d1.day} {MOIS[d1.month - 1]}"


def importance_dates(modele, x, doy, cloud, pad, torch):
    """(importance relative par date (B, T), logits). Recalcule le passage avant en exposant l'attention."""
    from src.models.temporal_transformer import date_encoding
    h = modele.proj(x)
    if modele.use_date:
        h = h + date_encoding(doy, modele.d_model)
    ignorer = pad.clone()
    if modele.use_mask:
        ignorer = ignorer | cloud
    B, T = ignorer.shape
    eye = torch.eye(T, device=x.device).unsqueeze(0)
    R = eye.repeat(B, 1, 1)
    for couche in modele.encoder.layers:
        sa, w = couche.self_attn(h, h, h, key_padding_mask=ignorer, need_weights=True, average_attn_weights=True)
        h = couche.norm1(h + sa)
        h = couche.norm2(h + couche._ff_block(h))
        R = (0.5 * w + 0.5 * eye) @ R
    valide = (~ignorer).float()
    n = valide.sum(1, keepdim=True)
    imp = (R * valide.unsqueeze(2)).sum(1) / n
    rel = imp * n * valide
    logits = modele.head((h * valide.unsqueeze(-1)).sum(1) / n)
    return rel, logits


def main():
    import torch
    from argparse import Namespace
    from src.train import construire_modele

    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="Experience_Transformer_Temporel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ensemble", default="test", choices=["val", "test", "test_annee_suivante"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    jeu = charger_jeu(cfg["data"]["npz"], cfg["data"]["split_csv"])
    t = tenseurs(jeu, a.ensemble, stats_normalisation(jeu))
    n_classes, n_dates, n_bandes = len(jeu["classes"]), t["x"].shape[1], t["x"].shape[2]
    arg = yaml.safe_load(open(f"results/{a.exp}/config_utilisee.yaml"))["arguments"]
    assert arg["model"] == "transformer_temporel", "L'attention n'est disponible que pour le Transformer temporel"
    modele = construire_modele(Namespace(model=arg["model"], sans_dates=arg.get("sans_dates", False),
                                         sans_masque=arg.get("sans_masque", False)), cfg, n_dates, n_classes, n_bandes).to(device)
    modele.load_state_dict(torch.load(f"results/{a.exp}/seed_{a.seed}/model.pt", map_location=device))
    modele.eval()

    S = np.zeros((2, n_classes, N_BINS)); C = np.zeros((2, n_classes, N_BINS))   # 0 = bien classées, 1 = erreurs
    with torch.no_grad():
        for i in range(0, len(t["y"]), 512):
            sl = slice(i, i + 512)
            xs, dy, cl, pd = (torch.from_numpy(t[k][sl]).to(device) for k in ("x", "doy", "cloud", "pad"))
            rel, logits = importance_dates(modele, xs, dy, cl, pd, torch)
            if i == 0:   # contrôle : notre passage avant donne les mêmes sorties que le modèle
                assert torch.allclose(logits, modele(xs, dy, cl, pd), atol=1e-4), "passage avant différent du modèle"
            rel, pred = rel.cpu().numpy(), logits.argmax(1).cpu().numpy()
            y, d, valide = t["y"][sl], t["doy"][sl], ~(t["cloud"][sl] | t["pad"][sl])
            b = np.minimum((d // LARGEUR).astype(int), N_BINS - 1)
            for k in range(len(y)):
                ok = int(pred[k] != y[k])
                np.add.at(S[ok, y[k]], b[k][valide[k]], rel[k][valide[k]])
                np.add.at(C[ok, y[k]], b[k][valide[k]], 1)
    moy = np.where(C > 0, S / np.maximum(C, 1), np.nan)
    tout = np.where(C.sum(0) > 0, S.sum(0) / np.maximum(C.sum(0), 1), np.nan)
    tout[C.sum(0) < 30] = np.nan

    sortie = {"experience": a.exp, "graine": a.seed, "ensemble": a.ensemble, "periodes": [libelle_bin(b) for b in range(N_BINS)],
              "attention_relative_par_classe": np.round(tout, 3).tolist(), "periodes_les_plus_importantes": {}}
    print(f"Périodes les plus regardées par classe ({a.exp}, graine {a.seed}, {a.ensemble}) ; 1,00 = attention uniforme")
    for c in range(n_classes):
        ordre = [b for b in np.argsort(-np.nan_to_num(tout[c], nan=-1))[:3]]
        sortie["periodes_les_plus_importantes"][str(c)] = [{"periode": libelle_bin(b), "attention_relative": round(float(tout[c, b]), 2)} for b in ordre]
        print(f"  classe {c:2d} : " + " ; ".join(f"{libelle_bin(b)} ({tout[c, b]:.2f})" for b in ordre))
    json.dump(sortie, open(f"results/Attention_{a.exp}_graine{a.seed}_{a.ensemble}.json", "w"), ensure_ascii=False, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results/figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    im = ax.imshow(tout, aspect="auto", cmap="viridis", vmin=0, vmax=np.nanpercentile(tout, 98))
    ax.set_xticks(range(0, N_BINS, 2)); ax.set_xticklabels([libelle_bin(b).split(" – ")[0] for b in range(0, N_BINS, 2)], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n_classes)); ax.set_ylabel("classe"); ax.set_xlabel("période de l'année agronomique")
    ax.set_title("Attention relative du Transformer temporel par classe et par période (1 = attention uniforme)")
    plt.colorbar(im, ax=ax); plt.tight_layout(); plt.savefig(f"results/figures/Figure_attention_par_classe_{a.ensemble}.png", dpi=140); plt.close()

    classes_erreur = [c for c in (1, 14, 15) if c < n_classes]
    fig, axs = plt.subplots(1, len(classes_erreur), figsize=(4.6 * len(classes_erreur), 3.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axs), classes_erreur):
        for ok, lab, col in ((0, "bien classées", "#1f77b4"), (1, "mal classées", "#d62728")):
            v = moy[ok, c].copy(); v[C[ok, c] < 10] = np.nan
            ax.plot(range(N_BINS), v, marker="o", ms=3, label=f"{lab} ({int((C[ok, c].sum()))} dates)", color=col)
        ax.set_title(f"classe {c}"); ax.set_xlabel("période (15 jours depuis le 1er sept.)"); ax.grid(alpha=0.3)
    np.atleast_1d(axs)[0].set_ylabel("attention relative"); np.atleast_1d(axs)[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/figures/Figure_attention_erreurs_{a.ensemble}.png", dpi=140); plt.close()


if __name__ == "__main__":
    main()
