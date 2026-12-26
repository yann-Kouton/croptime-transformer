import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score)


def evaluer(y_true, y_pred, n_classes):
    """Métriques du cahier des charges : exactitude globale et équilibrée, macro-F1, kappa, F1 par classe."""
    labels = list(range(n_classes))
    return {
        "exactitude_globale": float(accuracy_score(y_true, y_pred)),
        "exactitude_equilibree": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_par_classe": [float(v) for v in f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)],
        "matrice_confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
