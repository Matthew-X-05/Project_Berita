"""Metrik dan prosedur evaluasi."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def metrik_uji(y_true, y_pred) -> dict:
    return {"macro_f1": f1_score(y_true, y_pred, average="macro"), "akurasi": accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0)}


def bootstrap_ci(y_true, y_pred, n=500, seed=42, alpha=0.05):
    """Interval kepercayaan bootstrap untuk macro-F1."""
    rng = np.random.RandomState(seed); y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); m = len(y_true); s = []
    for _ in range(n):
        i = rng.randint(0, m, m); s.append(f1_score(y_true[i], y_pred[i], average="macro"))
    return tuple(np.percentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
