"""Figures de la fusion et de l'occlusion : python -m src.evaluation.figures"""
import glob
import json
import os

import numpy as np


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results/figures", exist_ok=True)

    def macro_f1(exp, ens):
        v = [json.load(open(f))[ens]["macro_f1"] for f in sorted(glob.glob(f"results/{exp}/seed_*/metrics.json"))]
        return np.mean(v), np.std(v)

    modeles = [("Experience_Transformer_Temporel", "Transformer temporel\n(réflectances seules)"), ("Experience_Fusion_Precoce", "Fusion\nprécoce"),
               ("Experience_Fusion_Intermediaire", "Fusion\nintermédiaire"), ("Experience_Fusion_Tardive", "Fusion\ntardive")]
    fig, ax = plt.subplots(figsize=(9, 4)); w = 0.38; x = np.arange(len(modeles))
    for k, (ens, lab, col) in enumerate([("test", "Test", "#1f77b4"), ("test_annee_suivante", "Test année suivante (2019)", "#ff7f0e")]):
        v = [macro_f1(e, ens) for e, _ in modeles]
        ax.bar(x + (k - 0.5) * w, [m for m, _ in v], w, yerr=[s for _, s in v], capsize=3, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in modeles], fontsize=9); ax.set_ylim(0.7, 0.88)
    ax.set_ylabel("macro-F1 (moyenne ± écart-type, 3 graines)"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Fusion spectre–indices et réflectances seules")
    plt.tight_layout(); plt.savefig("results/figures/Figure_fusion.png", dpi=140); plt.close()

    if os.path.exists("results/Occlusion_attention.json"):
        r = json.load(open("results/Occlusion_attention.json"))
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        for ax, ens, t in zip(axs, ["test", "test_annee_suivante"], ["Test", "Test année suivante (2019)"]):
            fr = [0.0, 0.1, 0.2, 0.3]
            top = [r[ens]["base"]] + [r[ens][str(f)]["plus_regardees"] for f in fr[1:]]
            alea = [r[ens]["base"]] + [r[ens][str(f)]["au_hasard"] for f in fr[1:]]
            ax.plot([100 * f for f in fr], top, "o-", color="#d62728", label="dates les plus regardées")
            ax.plot([100 * f for f in fr], alea, "o-", color="#1f77b4", label="dates au hasard")
            ax.set_xlabel("part des dates claires retirées (%)"); ax.set_title(t); ax.grid(alpha=0.3)
        axs[0].set_ylabel("macro-F1 (graine 0)"); axs[0].legend(fontsize=9)
        plt.tight_layout(); plt.savefig("results/figures/Figure_occlusion.png", dpi=140); plt.close()
    print("figures écrites dans results/figures/")


if __name__ == "__main__":
    main()
