"""Refait toutes les expériences du rapport, dans l'ordre, puis les tableaux.

  python reproduire_tout.py --verifier   # contrôle rapide de l'installation (quelques minutes au plus)
  python reproduire_tout.py              # reproduction complète (environ 1 heure 15 sur un GPU T4)

Prérequis : data/processed/timesen2crop_sub.npz (fourni dans l'archive) ; sinon le construire depuis les
données brutes avec `python -m src.data.build_dataset --sources data/raw/TimeSen2Crop`.
Les résultats sont écrits dans results/ (les résultats déjà présents sont écrasés ; GPU : à quelques millièmes près).
"""
import argparse
import os
import subprocess
import sys
import time

EXPERIENCES = ["--model rf", "--model tempcnn", "--model lstm", "--model transformer_standard",
               "--model transformer_temporel", "--model transformer_temporel --sans-masque",
               "--model transformer_temporel --sans-dates", "--model transformer_temporel --sans-dates --sans-masque",
               "--model transformer_temporel --sans-ponderation", "--model presto", "--model presto --sans-preentrainement", "--model fusion_precoce", "--model fusion_intermediaire", "--model fusion_tardive"]
BASELINES = ["Experience_Baseline_RandomForest", "Experience_Baseline_TempCNN", "Experience_Baseline_LSTM",
             "Experience_Baseline_Transformer_Standard", "Experience_Ablation_Sans_Masque", "Experience_Ablation_Sans_Dates", "Experience_Ablation_Sans_Ponderation_Classes", "Experience_Presto"]


def lancer(module, *args):
    cmd = [sys.executable, "-m", module, *args]
    print("\n$", " ".join(cmd), flush=True)
    debut = time.time()
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"Échec : {' '.join(cmd)}")
    print(f"  ({time.time() - debut:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verifier", action="store_true", help="contrôle rapide : 2 modèles, 1 graine, 2 époques, petits échantillons")
    a = ap.parse_args()
    npz = "data/processed/timesen2crop_sub.npz"
    if not os.path.exists(npz):
        if os.path.isdir("data/raw/TimeSen2Crop"):
            lancer("src.data.build_dataset", "--sources", "data/raw/TimeSen2Crop", "--max-par-tuile-classe", "400", "--sortie", npz)
        else:
            sys.exit(f"{npz} est absent et data/raw/TimeSen2Crop aussi : voir le README.")
    if a.verifier:
        for m in ("tempcnn", "transformer_temporel"):
            lancer("src.train", "--model", m, "--seeds", "0", "--epochs", "2", "--max-echantillons", "2000")
        print("\nInstallation vérifiée : les modèles s'entraînent et s'évaluent. Les dossiers *_essai de results/ peuvent être supprimés.")
        return
    t0 = time.time()
    for e in EXPERIENCES:
        lancer("src.train", *e.split())
    lancer("src.evaluation.resume")
    for b in BASELINES:
        for ens in ("test", "test_annee_suivante"):
            lancer("src.evaluation.comparaison", "--a", "Experience_Transformer_Temporel", "--b", b, "--ensemble", ens)
    for f in ("Experience_Fusion_Precoce", "Experience_Fusion_Intermediaire", "Experience_Fusion_Tardive"):
        lancer("src.evaluation.comparaison", "--a", f, "--b", "Experience_Transformer_Temporel", "--ensemble", "test")
        lancer("src.evaluation.comparaison", "--a", f, "--b", "Experience_Transformer_Temporel", "--ensemble", "test_annee_suivante")
    for e in ("Experience_Presto", "Experience_Presto_Sans_Preentrainement"):
        for ens in ("test", "test_annee_suivante"):
            lancer("src.evaluation.comparaison", "--a", e, "--b", "Experience_Transformer_Temporel", "--ensemble", ens)
    lancer("src.evaluation.robustesse")
    for ens in ("test", "test_annee_suivante"):
        lancer("src.evaluation.attention", "--exp", "Experience_Transformer_Temporel", "--seed", "0", "--ensemble", ens)
    lancer("src.evaluation.occlusion", "--exp", "Experience_Transformer_Temporel", "--seed", "0")
    lancer("src.evaluation.figures")
    print(f"\nTerminé en {(time.time() - t0) / 60:.0f} minutes. Tableaux : results/Tableau_resultats.md, results/Tableau_robustesse.md.")


if __name__ == "__main__":
    main()
