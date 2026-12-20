from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score


def evaluate(y_true, y_pred):
    return {
        "exactitude_globale": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
