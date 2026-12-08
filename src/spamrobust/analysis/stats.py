"""Statistical comparisons (step 8).

paired_bootstrap   augmented vs. baseline condition. Resamples TEST MESSAGES (config.N_BOOT
                   times). The same resampled multiset is applied to both conditions; per
                   message, TP/FP/FN are summed over training seeds and over the perturbed
                   copies in the test group, so the statistic is a pooled F1 difference.
                   Reports a 95% percentile CI, a two-sided bootstrap p-value and per-seed
                   deltas (mean-of-run F1, one value per paired training seed).
                   CAVEAT: the CI is conditional on the trained models. It captures test-set
                   sampling, not training-seed variance (see the per-seed deltas) nor the draw
                   of the 10%/30% subsets or of the LLM pool.
holm               Holm step-down adjustment, applied per table (one family per table).
decomposition      delta recall / precision / FPR vs. `none` (mean-of-run metrics).
cross_table        100% data: F1 of char_sub / char_space / char training per test type.
near_duplicates    test messages whose char 3-gram TF-IDF cosine to some TRAINING message is
                   >= config.NEAR_DUP_THRESHOLD (exact dedup misses reformatted spam).
near_dup_sensitivity  pooled F1 and deltas vs `none` on all test messages vs. on the
                   test messages that have no near-duplicate in training.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .. import config
from ..data import load_splits
from ..metrics import f1_from_counts
from ..perturb import TEST_SET_ORDER
from .results import Results, load_preds

TEST_GROUPS = {
    "clean": [0],
    "char_avg": [i for i, (k, _) in enumerate(TEST_SET_ORDER) if k in ("sub", "space")],
    "typo": [i for i, (k, _) in enumerate(TEST_SET_ORDER) if k == "typo"],
}


def resample_weights(n, n_boot=config.N_BOOT, seed=config.BOOT_SEED):
    """(n_boot, n) multiplicities of each message in each bootstrap resample."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx])


def pooled_counts(P, rows, y):
    """Per-message TP/FP/FN counts summed over seeds and the selected test-set rows."""
    sel = P[:, rows, :].reshape(-1, len(y))
    pos = y == 1
    return ((sel == 1) & pos).sum(0), ((sel == 1) & ~pos).sum(0), ((sel == 0) & pos).sum(0)


def pooled_f1(P, rows, y, mask=None):
    tp, fp, fn = pooled_counts(P, rows, y)
    if mask is not None:
        tp, fp, fn = tp[mask], fp[mask], fn[mask]
    return float(f1_from_counts(tp.sum(), fp.sum(), fn.sum()))


def per_seed_deltas(P_aug, P_base, rows, y):
    """For each paired seed: mean over the group's test sets of F1(aug) - F1(base)."""
    out = []
    for a, b in zip(P_aug, P_base):
        da = [pooled_f1(a[None], [r], y) for r in rows]
        db = [pooled_f1(b[None], [r], y) for r in rows]
        out.append(float(np.mean(da) - np.mean(db)))
    return out


def paired_delta(P_aug, P_base, rows, y, weights):
    """Point estimate and bootstrap distribution of pooled F1(aug) - F1(base)."""
    k = min(len(P_aug), len(P_base))           # pair the same seeds
    ta, fa, na = pooled_counts(P_aug[:k], rows, y)
    tb, fb, nb = pooled_counts(P_base[:k], rows, y)
    f1_base = float(f1_from_counts(tb.sum(), fb.sum(), nb.sum()))
    point = float(f1_from_counts(ta.sum(), fa.sum(), na.sum())) - f1_base
    dist = f1_from_counts(weights @ ta, weights @ fa, weights @ na) - f1_from_counts(weights @ tb, weights @ fb, weights @ nb)
    return point, dist, f1_base, k


def bootstrap_p(dist):
    """Two-sided bootstrap p-value for H0: delta = 0 (share of resamples on the other side, x2)."""
    return float(min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean())))


def holm(pvals, alpha=config.ALPHA):
    """Boolean array: rejected under Holm's step-down procedure at family-wise level alpha."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    reject = np.zeros(len(p), bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            reject[i] = True
        else:
            break
    return reject


def paired_bootstrap(res: Results, baselines=("none", "dup"), conds=("char", "eda", "llm", "dup")) -> pd.DataFrame:
    _, _, test = load_splits()
    y = test["y"].values
    weights = resample_weights(len(y))
    rows = []
    for m in res.models:
        for s in config.TRAIN_SIZES:
            for base in baselines:
                P_base = load_preds(m, s, base)
                if P_base is None:
                    continue
                for cond in conds:
                    if cond == base:
                        continue
                    P_aug = load_preds(m, s, cond)
                    if P_aug is None:
                        continue
                    for group, idx in TEST_GROUPS.items():
                        delta, dist, f1_base, k = paired_delta(P_aug, P_base, idx, y, weights)
                        lo, hi = np.percentile(dist, [2.5, 97.5])
                        sd = per_seed_deltas(P_aug[:k], P_base[:k], idx, y)
                        rows.append(dict(model=m, size=s, condition=cond, baseline=base, test=group,
                                         f1_baseline=f1_base, delta=delta, ci_low=float(lo), ci_high=float(hi),
                                         p_boot=bootstrap_p(dist), ci_excludes_0=bool(lo > 0 or hi < 0),
                                         seeds=k, seed_deltas=" ".join(f"{d:+.4f}" for d in sd),
                                         seeds_same_sign=int(sum(np.sign(d) == np.sign(delta) for d in sd))))
    return pd.DataFrame(rows)


def decomposition(res: Results) -> pd.DataFrame:
    rows = []
    for m in res.models:
        for s in config.TRAIN_SIZES:
            for cond in ["dup", "char", "eda", "llm"]:
                for pert in ["clean", "char_avg"]:
                    r = {"model": m, "size": s, "condition": cond, "test": pert}
                    vals = {met: res.get(m, s, cond, pert, met) - res.get(m, s, "none", pert, met)
                            for met in ["spam_f1", "spam_precision", "spam_recall", "false_positive_rate"]}
                    if not any(np.isnan(v) for v in vals.values()):
                        r.update({f"d_{k}": v for k, v in vals.items()})
                        rows.append(r)
    return pd.DataFrame(rows)


def cross_table(res: Results) -> pd.DataFrame:
    ps = res.per_seed
    sub = ps[(ps["size"] == 100) & ps.condition.isin(["none", "char_sub", "char_space", "char"]) &
             ps.perturbation.isin(["clean", "sub", "space", "typo"])]
    tab = sub.groupby(["model", "condition", "perturbation"])["spam_f1"].mean().unstack("perturbation")
    return tab[["clean", "sub", "space", "typo"]]


def near_duplicates(threshold=config.NEAR_DUP_THRESHOLD):
    """(boolean mask over test messages, max cosine to any training message)."""
    train, _, test = load_splits()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True)
    vec.fit(pd.concat([train.text, test.text]))
    sim = cosine_similarity(vec.transform(test.text), vec.transform(train.text)).max(axis=1)
    return sim >= threshold, sim


def near_dup_sensitivity(res: Results, conds=("none", "dup", "char", "eda", "llm")) -> pd.DataFrame:
    _, _, test = load_splits()
    y = test["y"].values
    near, _ = near_duplicates()
    keep = ~near
    rows = []
    for m in res.models:
        for s in config.TRAIN_SIZES:
            base = load_preds(m, s, "none")
            if base is None:
                continue
            for cond in conds:
                P = load_preds(m, s, cond)
                if P is None:
                    continue
                k = min(len(P), len(base))
                for group, idx in TEST_GROUPS.items():
                    f_all, f_kept = pooled_f1(P[:k], idx, y), pooled_f1(P[:k], idx, y, keep)
                    b_all, b_kept = pooled_f1(base[:k], idx, y), pooled_f1(base[:k], idx, y, keep)
                    rows.append(dict(model=m, size=s, condition=cond, test=group, f1_all=f_all,
                                     f1_no_near_dup=f_kept, delta_vs_none_all=f_all - b_all,
                                     delta_vs_none_no_near_dup=f_kept - b_kept))
    out = pd.DataFrame(rows)
    out.attrs.update(n_near=int(near.sum()), n_near_spam=int((near & (y == 1)).sum()), n_test=len(y))
    return out
