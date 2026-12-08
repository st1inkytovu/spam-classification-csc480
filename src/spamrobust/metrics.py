"""The single evaluation function used for every model, condition and test set.

Spam is the positive class (1). Unchanged from the original common.py.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def evaluate_predictions(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "spam_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "spam_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "spam_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def f1_from_counts(tp, fp, fn):
    """Vectorised spam F1 from confusion counts (0 when there are no positives at all)."""
    tp, fp, fn = np.asarray(tp, float), np.asarray(fp, float), np.asarray(fn, float)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
