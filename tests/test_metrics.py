import numpy as np
from sklearn.metrics import f1_score

from spamrobust.metrics import evaluate_predictions, f1_from_counts


def test_known_confusion():
    y = [1, 1, 1, 0, 0, 0, 0]
    p = [1, 1, 0, 1, 0, 0, 0]
    r = evaluate_predictions(y, p)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 3)
    assert r["spam_precision"] == 2 / 3 and r["spam_recall"] == 2 / 3
    assert r["false_positive_rate"] == 1 / 4
    assert np.isclose(r["spam_f1"], 2 / 3)


def test_no_positive_predictions_is_zero_not_error():
    r = evaluate_predictions([1, 0, 0], [0, 0, 0])
    assert r["spam_f1"] == 0 and r["spam_precision"] == 0


def test_f1_from_counts_matches_sklearn():
    rs = np.random.default_rng(1)
    for _ in range(50):
        y, p = rs.integers(0, 2, 100), rs.integers(0, 2, 100)
        tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
        assert np.isclose(f1_from_counts(tp, fp, fn), f1_score(y, p, zero_division=0))
