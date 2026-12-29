"""Entraînement et évaluation communs à tous les modèles (même découpage, même budget, 3 graines).

Exemples :
  python -m src.train --model rf
  python -m src.train --model tempcnn
  python -m src.train --model lstm
  python -m src.train --model transformer_standard
  python -m src.train --model transformer_temporel
  python -m src.train --model transformer_temporel --sans-masque     # ablation
  python -m src.train --model transformer_temporel --sans-dates      # ablation
  python -m src.train --model tempcnn --max-echantillons 2000 --epochs 2 --seeds 0   # essai rapide
"""
import argparse
import copy
import json
import os
import platform
import time

import numpy as np
import yaml

from src.data.preparation import ENSEMBLES, charger_jeu, stats_indices, stats_normalisation, tenseurs, tenseurs_presto
from src.evaluation.metrics import evaluer

NOMS_PAR_DEFAUT = {"rf": "Experience_Baseline_RandomForest", "tempcnn": "Experience_Baseline_TempCNN",
                   "lstm": "Experience_Baseline_LSTM",
                   "transformer_standard": "Experience_Baseline_Transformer_Standard",
                   "transformer_temporel": "Experience_Transformer_Temporel",
                   "fusion_precoce": "Experience_Fusion_Precoce", "fusion_intermediaire": "Experience_Fusion_Intermediaire",
                   "fusion_tardive": "Experience_Fusion_Tardive", "presto": "Experience_Presto"}
MODELES = list(NOMS_PAR_DEFAUT)
EVALUES = ["val", "test", "test_annee_suivante"]


def nom_experience(a):
    if a.nom:
        return a.nom
    if a.model == "presto" and a.sans_preentrainement:
        nom = "Experience_Presto_Sans_Preentrainement"
    elif a.model == "transformer_temporel" and a.sans_ponderation and not (a.sans_dates or a.sans_masque):
        nom = "Experience_Ablation_Sans_Ponderation_Classes"
    elif a.model == "transformer_temporel" and (a.sans_dates or a.sans_masque):
        suffixe = "_".join(p for p, f in (("Dates", a.sans_dates), ("Masque", a.sans_masque)) if f)
        nom = "Experience_Ablation_Sans_" + suffixe.replace("_", "_Ni_")
    else:
        nom = NOMS_PAR_DEFAUT[a.model]
    return nom + ("_essai" if a.max_echantillons else "")


def environnement():
    import pandas, scipy, sklearn
    info = {"python": platform.python_version(), "systeme": platform.platform(), "processeur": platform.processor(),
            "cpu": os.cpu_count(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "pyyaml": yaml.__version__}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return info


def construire_modele(a, cfg, n_dates, n_classes, n_bandes, n_ind=0):
    from src.models.baselines import LSTMClassifieur, TempCNN, TransformerStandard
    from src.models.fusion import FusionIntermediaire, FusionTardive
    from src.models.presto_classifieur import PrestoClassifieur
    from src.models.temporal_transformer import TemporalTransformer
    m = cfg["model"]
    if a.model == "presto":
        return PrestoClassifieur(n_classes, pre_entraine=not getattr(a, "sans_preentrainement", False))
    if a.model == "tempcnn":
        return TempCNN(n_bandes, n_classes, n_dates, m["cnn_hidden"], m["cnn_kernel"], m["dropout"])
    if a.model == "lstm":
        return LSTMClassifieur(n_bandes, n_classes, m["lstm_hidden"], m["lstm_layers"], m["dropout"])
    if a.model == "transformer_standard":
        return TransformerStandard(n_bandes, n_classes, m["d_model"], m["n_heads"], m["n_layers"])
    if a.model == "fusion_intermediaire":
        return FusionIntermediaire(n_bandes, n_ind, n_classes, m["d_model"], m["n_heads"])
    if a.model == "fusion_tardive":
        return FusionTardive(n_bandes, n_ind, n_classes, m["d_model"], m["n_heads"], m["n_layers"])
    return TemporalTransformer(n_bandes, n_classes, m["d_model"], m["n_heads"], m["n_layers"],
                               use_date_encoding=not a.sans_dates, use_cloud_mask=not a.sans_masque)


_CACHE_PRESTO = {}


def tenseurs_modele(nom_modele, jeu, stats, max_echantillons=None):
    """Tenseurs de chaque ensemble, avec le flux d'indices pour les modèles de fusion.
    Fusion précoce : les 3 indices sont concaténés aux 9 bandes (12 variables par date)."""
    if nom_modele == "presto":
        cle = (nom_modele, max_echantillons)
        if cle not in _CACHE_PRESTO:   # composites mensuels : calculés une seule fois par exécution
            _CACHE_PRESTO[cle] = {e: tenseurs_presto(jeu, e, max_echantillons) for e in ENSEMBLES}
        return _CACHE_PRESTO[cle]
    fusion = nom_modele.startswith("fusion_")
    st_ind = stats_indices(jeu) if fusion else None
    T = {e: tenseurs(jeu, e, stats, max_echantillons, st_ind) for e in ENSEMBLES}
    if nom_modele == "fusion_precoce":
        for t in T.values():
            t["x"] = np.concatenate([t["x"], t.pop("ind")], -1)
    return T


def lot(t, ids, torch, device):
    sortie = [torch.from_numpy(t[k][ids]).to(device) for k in ("x", "doy", "cloud", "pad")]
    if "ind" in t:
        sortie.append(torch.from_numpy(t["ind"][ids]).to(device))
    return tuple(sortie)


def predire(modele, t, torch, device, taille=1024):
    modele.eval()
    sortie = []
    with torch.no_grad():
        for i in range(0, len(t["y"]), taille):
            ids = np.arange(i, min(i + taille, len(t["y"])))
            sortie.append(modele(*lot(t, ids, torch, device)).argmax(1).cpu().numpy())
    return np.concatenate(sortie)


def cout_calcul(modele, t, torch, device, a=None, cfg=None):
    """Paramètres, FLOPs par série (propagation avant, 1 multiplication-addition = 2 FLOPs), temps d'inférence."""
    info = {"parametres": int(sum(p.numel() for p in modele.parameters()))}
    try:
        from torch.utils.flop_counter import FlopCounterMode
        # Copie en mode entraînement : le chemin rapide de PyTorch en évaluation n'est pas vu par le compteur.
        copie = copy.deepcopy(modele).train()
        with FlopCounterMode(display=False) as fc:
            copie(*lot(t, np.arange(2), torch, device))
        info["flops_par_serie"] = int(fc.get_total_flops() // 2)
        if a is not None and a.model == "lstm":   # le compteur ignore les LSTM : calcul analytique
            h, n_dates, entree = cfg["model"]["lstm_hidden"], t["x"].shape[1], t["x"].shape[2] + 1
            flops = 0
            for _ in range(cfg["model"]["lstm_layers"]):
                flops += n_dates * 2 * 4 * h * (entree + h)
                entree = h
            info["flops_par_serie"] += int(flops)
    except Exception as e:
        info["flops_par_serie"] = None
        info["flops_erreur"] = str(e)[:120]
    sous = {k: v[:1000] for k, v in t.items()}
    debut = time.time()
    predire(modele, sous, torch, device)
    info["temps_inference_s_pour_1000_series"] = round(time.time() - debut, 3)
    return info


def lancer_profond(a, cfg, jeu, stats, graine, dossier):
    import torch
    import torch.nn as nn
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    torch.manual_seed(graine); np.random.seed(graine)
    torch.backends.cudnn.deterministic = True
    n_classes = len(jeu["classes"])
    T = tenseurs_modele(a.model, jeu, stats, a.max_echantillons)
    n_dates, n_bandes = T["train"]["x"].shape[1], T["train"]["x"].shape[2]
    n_ind = T["train"]["ind"].shape[2] if "ind" in T["train"] else 0
    modele = construire_modele(a, cfg, n_dates, n_classes, n_bandes, n_ind).to(device)
    tr = cfg["training"]
    poids = None
    if tr["class_weights"] and not a.sans_ponderation:
        n = np.bincount(T["train"]["y"], minlength=n_classes).astype(np.float32)
        poids = torch.tensor(len(T["train"]["y"]) / (n_classes * np.maximum(n, 1)), device=device)
    perte = nn.CrossEntropyLoss(weight=poids)
    hp = cfg["presto"] if a.model == "presto" else tr   # Presto : réglages du papier (lr 3e-4, décroissance 0,05)
    opt = torch.optim.AdamW([p for p in modele.parameters() if p.requires_grad], lr=hp["lr"], weight_decay=hp["weight_decay"])
    y_tr = torch.from_numpy(T["train"]["y"]).to(device)
    meilleur, etat, historique, debut = -1.0, None, [], time.time()
    for ep in range(1, (a.epochs or tr["epochs"]) + 1):
        modele.train()
        perm = np.random.permutation(len(y_tr))
        total = 0.0
        for i in range(0, len(perm), tr["batch_size"]):
            ids = perm[i:i + tr["batch_size"]]
            if len(ids) < 2:
                continue
            opt.zero_grad()
            sortie = modele(*lot(T["train"], ids, torch, device))
            if sortie.dim() == 3:   # fusion tardive : une perte par flux, moyennée
                l = sum(perte(sortie[:, k], y_tr[ids]) for k in range(sortie.shape[1])) / sortie.shape[1]
            else:
                l = perte(sortie, y_tr[ids])
            l.backward(); opt.step()
            total += l.item() * len(ids)
        f1 = evaluer(T["val"]["y"], predire(modele, T["val"], torch, device), n_classes)["macro_f1"]
        historique.append({"epoque": ep, "perte_train": total / len(perm), "macro_f1_val": f1})
        print(f"  graine {graine} | époque {ep:3d} | perte {total/len(perm):.4f} | macro-F1 val {f1:.4f}", flush=True)
        if f1 > meilleur:
            meilleur, etat = f1, copy.deepcopy(modele.state_dict())
    duree = time.time() - debut
    modele.load_state_dict(etat)
    torch.save(etat, os.path.join(dossier, "model.pt"))
    preds = {e: predire(modele, T[e], torch, device) for e in EVALUES}
    cout = cout_calcul(modele, T["test"], torch, device, a, cfg)
    cout["temps_entrainement_s"] = round(duree, 1)
    cout["materiel"] = str(device) if device.type == "cpu" else torch.cuda.get_device_name(0)
    return {e: T[e]["y"] for e in EVALUES}, preds, cout, historique


def caracteristiques_rf(jeu, idx, n_points):
    """Chaque bande est interpolée sur une grille fixe de dates (jours de l'année) à partir des dates claires."""
    grille = np.linspace(0, 365, n_points)
    sortie = np.empty((len(idx), jeu["x"].shape[2] * n_points), np.float32)
    for k, i in enumerate(idx):
        c = jeu["clair"][i]
        d, v = jeu["doy"][i][c], jeu["x"][i][c].astype(np.float32)
        o = np.argsort(d)
        sortie[k] = np.concatenate([np.interp(grille, d[o], v[o][:, b]) for b in range(v.shape[1])])
    return sortie


def lancer_rf(a, cfg, jeu, graine):
    from sklearn.ensemble import RandomForestClassifier
    idx = {e: tenseurs(jeu, e, (0, 1), a.max_echantillons)["idx"] for e in ENSEMBLES}
    X = {e: caracteristiques_rf(jeu, idx[e], cfg["rf"]["n_points_grille"]) for e in ENSEMBLES}
    y = {e: jeu["y"][idx[e]] for e in ENSEMBLES}
    debut = time.time()
    rf = RandomForestClassifier(cfg["rf"]["n_estimators"], class_weight="balanced", n_jobs=-1, random_state=graine)
    rf.fit(X["train"], y["train"])
    duree = time.time() - debut
    t0 = time.time()
    preds = {e: rf.predict(X[e]) for e in EVALUES}
    cout = {"parametres": int(sum(t.tree_.node_count for t in rf.estimators_)), "flops_par_serie": None,
            "temps_entrainement_s": round(duree, 1), "temps_inference_s_pour_1000_series": round((time.time() - t0) / max(1, sum(len(y[e]) for e in EVALUES)) * 1000, 3),
            "materiel": "cpu"}
    return {e: y[e] for e in EVALUES}, preds, cout, []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELES)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--nom")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--epochs", type=int)
    p.add_argument("--sans-dates", action="store_true")
    p.add_argument("--sans-masque", action="store_true")
    p.add_argument("--sans-preentrainement", action="store_true", help="Presto initialisé au hasard (ablation du pré-entraînement)")
    p.add_argument("--sans-ponderation", action="store_true", help="ablation : perte non pondérée par classe")
    p.add_argument("--max-echantillons", type=int, help="essai rapide : sous-échantillonne chaque ensemble")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    nom = nom_experience(a)
    racine = os.path.join("results", nom)
    os.makedirs(racine, exist_ok=True)
    yaml.safe_dump({"arguments": vars(a), "config": cfg}, open(os.path.join(racine, "config_utilisee.yaml"), "w"), allow_unicode=True)
    json.dump(environnement(), open(os.path.join(racine, "environnement.json"), "w"), indent=1)

    jeu = charger_jeu(cfg["data"]["npz"], cfg["data"]["split_csv"])
    print(f"{nom} : {len(jeu['y'])} séries ({jeu['n_retires']} sans date claire retirées), "
          + ", ".join(f"{e}={len(jeu['indices'][e])}" for e in ENSEMBLES), flush=True)
    stats = stats_normalisation(jeu)
    n_classes = len(jeu["classes"])
    resultats = []
    for graine in (a.seeds or cfg["training"]["seeds"]):
        dossier = os.path.join(racine, f"seed_{graine}")
        os.makedirs(dossier, exist_ok=True)
        if a.model == "rf":
            vrais, preds, cout, hist = lancer_rf(a, cfg, jeu, graine)
        else:
            vrais, preds, cout, hist = lancer_profond(a, cfg, jeu, stats, graine, dossier)
        m = {e: evaluer(vrais[e], preds[e], n_classes) for e in EVALUES}
        m["cout"] = cout
        json.dump(m, open(os.path.join(dossier, "metrics.json"), "w"), indent=1)
        json.dump(hist, open(os.path.join(dossier, "historique.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(dossier, "predictions.npz"),
                            **{f"{e}_{k}": v for e in EVALUES for k, v in (("y_true", vrais[e]), ("y_pred", preds[e]))})
        resultats.append(m)
        print(f"graine {graine} -> macro-F1 val {m['val']['macro_f1']:.4f} | test {m['test']['macro_f1']:.4f} "
              f"| test année suivante {m['test_annee_suivante']['macro_f1']:.4f}", flush=True)
    resume = {}
    for e in EVALUES:
        resume[e] = {k: {"moyenne": float(np.mean([r[e][k] for r in resultats])), "ecart_type": float(np.std([r[e][k] for r in resultats]))}
                     for k in ("exactitude_globale", "exactitude_equilibree", "macro_f1", "kappa")}
    json.dump(resume, open(os.path.join(racine, "resume.json"), "w"), indent=1)
    print("Résumé (moyenne ± écart-type sur les graines) :")
    for e in EVALUES:
        print(f"  {e:20s} macro-F1 {resume[e]['macro_f1']['moyenne']:.4f} ± {resume[e]['macro_f1']['ecart_type']:.4f}")


if __name__ == "__main__":
    main()
