"""Construit un fichier compact (.npz) à partir de TimeSen2Crop, SANS tout décompresser.

Lit directement dans des archives .zip ou des dossiers, ne garde qu'un sous-échantillon
par (tuile, culture), puis écrit un seul fichier. Évite de copier des millions de petits CSV.

Exemple :
  python -m src.data.build_dataset --sources data/raw/32TNT.zip data/raw/32TMT.zip \
      --max-par-tuile-classe 400 --sortie data/processed/timesen2crop_sub.npz
"""
import argparse
import os
import zipfile
from collections import defaultdict

import numpy as np

from src.data.timesen2crop import lire_dates, lire_echantillon


class Source:
    """Abstraction d'un dossier ou d'une archive zip."""

    def __init__(self, chemin):
        self.chemin = chemin
        self.nom = os.path.splitext(os.path.basename(chemin.rstrip("/\\")))[0]
        self.zip = zipfile.ZipFile(chemin) if chemin.lower().endswith(".zip") else None

    def liste(self):
        if self.zip:
            return [n for n in self.zip.namelist() if not n.endswith("/")]
        sortie = []
        for racine, _, fichiers in os.walk(self.chemin):
            for f in fichiers:
                sortie.append(os.path.relpath(os.path.join(racine, f), self.chemin).replace(os.sep, "/"))
        return sortie

    def lire(self, nom):
        if self.zip:
            return self.zip.read(nom)
        with open(os.path.join(self.chemin, nom), "rb") as f:
            return f.read()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True, help="dossiers ou .zip")
    p.add_argument("--max-par-tuile-classe", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sortie", default="data/processed/timesen2crop_sub.npz")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    groupes = defaultdict(list)          # (tuile, culture) -> [(source, chemin)]
    dates_tuile = {}                      # tuile -> (T,) jours
    for chemin in a.sources:
        src = Source(chemin)
        for n in src.liste():
            parts = n.split("/")
            if parts[-1].lower() == "dates.csv":
                prefixe = parts[:-1]
                tuile = prefixe[-1] if prefixe else src.nom
                dates_tuile[tuile] = lire_dates(src.lire(n))
            elif parts[-1].lower().endswith(".csv") and len(parts) >= 2:
                prefixe = parts[:-2]
                tuile = prefixe[-1] if prefixe else src.nom
                groupes[(tuile, parts[-2])].append((src, n))

    noms = {c for _, c in groupes}
    classes = sorted(noms, key=int) if all(c.isdigit() for c in noms) else sorted(noms)
    idx_classe = {c: i for i, c in enumerate(classes)}
    tmax = max(len(d) for d in dates_tuile.values())
    print(f"{len(dates_tuile)} tuile(s), {len(classes)} classes, T max = {tmax}")
    # année agronomique de chaque tuile : 2017 (sept. 2017 - août 2018) ou 2018 (année suivante)
    annee_tuile = {t: 2017 + int(d.min() // 365) for t, d in dates_tuile.items()}
    for t, d in sorted(dates_tuile.items()):
        print(f"  tuile {t}: {len(d)} dates, jours {d.min()} à {d.max()}, année agronomique {annee_tuile[t]}")

    X, D, M, Y, T, A = [], [], [], [], [], []
    for (tuile, cls), liste in sorted(groupes.items()):
        if tuile not in dates_tuile:
            print(f"  ! pas de dates.csv pour la tuile {tuile}, ignorée")
            continue
        liste = sorted(liste, key=lambda c: c[1])   # ordre fixe : le tirage ne dépend pas du système de fichiers
        choix = rng.permutation(len(liste))[: a.max_par_tuile_classe]
        jours = dates_tuile[tuile]
        for k in choix:
            src, n = liste[k]
            x, flag = lire_echantillon(src.lire(n))
            t = len(jours)
            if len(x) != t:
                print(f"  ! {tuile}/{cls}: {len(x)} lignes pour {t} dates, ignoré")
                continue
            xp = np.zeros((tmax, x.shape[1]), np.uint16); xp[:t] = x
            dp = np.zeros(tmax, np.int16); dp[:t] = jours
            mp = np.ones(tmax, bool); mp[:t] = flag != 0   # le remplissage est masqué
            X.append(xp); D.append(dp); M.append(mp); Y.append(idx_classe[cls]); T.append(tuile); A.append(annee_tuile[tuile])
        print(f"  {tuile}/{cls}: {len(choix)} retenus sur {len(liste)}")

    os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)
    np.savez_compressed(a.sortie, x=np.stack(X), days=np.stack(D), mask=np.stack(M),
                        y=np.array(Y, np.int8), tuile=np.array(T), annee=np.array(A, np.int16), classes=np.array(classes))
    print(f"Écrit {a.sortie} : {len(Y)} échantillons")


if __name__ == "__main__":
    main()
