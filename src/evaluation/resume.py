"""Tableau récapitulatif de toutes les expériences : python -m src.evaluation.resume"""
import glob
import json
import os

COLONNES = [("val", "macro_f1", "macro-F1 val"), ("test", "macro_f1", "macro-F1 test"),
            ("test", "exactitude_equilibree", "exact. équilibrée test"), ("test", "kappa", "kappa test"),
            ("test_annee_suivante", "macro_f1", "macro-F1 test 2019")]


def main(sortie="results/Tableau_resultats.md"):
    lignes = ["| Expérience | " + " | ".join(c[2] for c in COLONNES) + " | paramètres | entraînement (s) |",
              "|---|" + "---|" * (len(COLONNES) + 2)]
    for dossier in sorted(glob.glob("results/Experience_*")):
        if dossier.endswith("_essai"):
            continue
        f = os.path.join(dossier, "resume.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        cases = [f"{r[e][k]['moyenne']:.3f} ± {r[e][k]['ecart_type']:.3f}" for e, k, _ in COLONNES]
        cout = json.load(open(glob.glob(os.path.join(dossier, "seed_*", "metrics.json"))[0]))["cout"]
        lignes.append(f"| {os.path.basename(dossier)} | " + " | ".join(cases)
                      + f" | {cout['parametres']:,} | {cout['temps_entrainement_s']} |")
    open(sortie, "w").write("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
