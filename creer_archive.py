"""Crée l'archive à soumettre : python creer_archive.py [--sans-poids]

Contient le code, les configurations, le découpage, les résultats, le rapport, les notebooks,
le meilleur modèle, le fichier de données compact (data/processed/*.npz, avec son empreinte SHA-256)
et les poids de chaque graine (nécessaires pour refaire la robustesse et l'attention sans réentraîner).
Exclut : données brutes (data/raw), environnements virtuels, caches et .git.
"""
import argparse
import hashlib
import os
import zipfile

SORTIE = "Groupe9_Projet1_Deep_Learning.zip"
EXCLUS_DOSSIERS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", ".idea", ".vscode"}


def exclu(chemin, sans_poids):
    p = chemin.replace(os.sep, "/")
    if p.startswith("data/raw/") or p == SORTIE or p.endswith((".pyc", ".DS_Store")):
        return True
    if sans_poids and p.endswith(".pt") and not p.startswith("models/best/"):
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sans-poids", action="store_true", help="n'inclut pas les poids de chaque graine (archive plus légère)")
    a = ap.parse_args()
    npz = "data/processed/timesen2crop_sub.npz"
    if os.path.exists(npz):
        h = hashlib.sha256(open(npz, "rb").read()).hexdigest()
        open(npz + ".sha256", "w").write(f"{h}  timesen2crop_sub.npz\n")
        print("SHA-256 des données compactes :", h)
    else:
        print(f"ATTENTION : {npz} est absent de l'archive (à construire avec src.data.build_dataset).")
    n = 0
    with zipfile.ZipFile(SORTIE, "w", zipfile.ZIP_DEFLATED) as z:
        for racine, dossiers, fichiers in os.walk("."):
            dossiers[:] = [d for d in dossiers if d not in EXCLUS_DOSSIERS]
            for f in fichiers:
                chemin = os.path.relpath(os.path.join(racine, f), ".")
                if not exclu(chemin, a.sans_poids):
                    z.write(chemin, os.path.join("Groupe9_Projet1_Deep_Learning", chemin)); n += 1
    print(f"{SORTIE} : {n} fichiers, {os.path.getsize(SORTIE) / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
