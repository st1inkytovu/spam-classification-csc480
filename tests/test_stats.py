import numpy as np

from spamrobust.analysis.stats import paired_delta, pooled_counts, resample_weights
from spamrobust.metrics import f1_from_counts


def fake(seed, n_seeds=3, n_sets=10, n=200):
    return np.random.default_rng(seed).integers(0, 2, (n_seeds, n_sets, n)).astype(np.int8)


def test_identical_predictions_give_zero_delta():
    y = np.random.default_rng(0).integers(0, 2, 200)
    P = fake(1)
    d, dist, _, _ = paired_delta(P, P, [1, 2, 3], y, resample_weights(200, 200, 0))
    assert d == 0 and np.all(dist == 0)


def test_pooled_counts_equal_direct_counting():
    y = np.random.default_rng(0).integers(0, 2, 200)
    P = fake(2)
    tp, fp, fn = pooled_counts(P, [0, 4], y)
    sel = P[:, [0, 4], :]
    assert tp.sum() == ((sel == 1) & (y == 1)).sum()
    assert fp.sum() == ((sel == 1) & (y == 0)).sum()
    assert fn.sum() == ((sel == 0) & (y == 1)).sum()


def test_resample_weights_sum_to_n():
    w = resample_weights(50, 100, 3)
    assert w.shape == (100, 50) and (w.sum(1) == 50).all()


def test_perfect_vs_worse_is_positive_and_significant():
    rs = np.random.default_rng(0)
    y = rs.integers(0, 2, 300)
    good = np.broadcast_to(y, (3, 10, 300)).astype(np.int8)
    bad = good.copy(); bad[:, :, :60] = 1 - bad[:, :, :60]
    d, dist, f1b, _ = paired_delta(good, bad, [1, 2], y, resample_weights(300, 500, 1))
    assert d > 0 and np.percentile(dist, 2.5) > 0
    assert np.isclose(d + f1b, 1.0)


def test_holm():
    from spamrobust.analysis.stats import holm
    assert list(holm([0.01, 0.04, 0.03, 0.5])) == [True, False, False, False]
    assert list(holm([0.001, 0.01, 0.02])) == [True, True, True]


def test_bootstrap_p_two_sided():
    from spamrobust.analysis.stats import bootstrap_p
    assert bootstrap_p(np.array([1.0, 2.0, 3.0])) == 0.0
    assert bootstrap_p(np.array([-1.0, 1.0])) == 1.0


def test_no_negative_zero_in_tables():
    from spamrobust.analysis.tables import _num
    assert _num(-0.0004 * 100, "+.1f") == "+0.0" and _num(-0.06, "+.1f") == "-0.1"
