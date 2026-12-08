"""Manual-verification support (proposal Sec. 5: "verify a subsample of the produced
output manually"). Writes review/augmentation_review.csv: a stratified random sample
of every augmentation method (original beside augmented) plus a sample of the LLM
pool, with blank columns for the human reviewer; returns automatic quality stats."""
import random

import numpy as np
import pandas as pd

from . import config
from .augment.eda import eda_text
from .data import load_splits
from .perturb import perturb_text

BLANK = dict(label_still_correct="", readable="", notes="")


def augment_one(method, text, rng):
    return perturb_text(text, "mixed", rng) if method == "char" else eda_text(text, rng)


def make_review_sheet(n_per_class=15, n_llm_spam=30, n_llm_ham=70):
    train, _, _ = load_splits()
    rows, stats = [], []
    for method in ["char", "eda"]:
        rng = random.Random(42)
        aug = [augment_one(method, t, rng) for t in train["text"]]
        stats.append(dict(method=method,
                          frac_changed=float(np.mean([a != t for a, t in zip(aug, train["text"])])),
                          mean_abs_word_count_change=float(np.mean(
                              [abs(len(a.split()) - len(t.split())) for a, t in zip(aug, train["text"])]))))
        sample = pd.concat([train[train.y == 1].sample(n_per_class, random_state=3),
                            train[train.y == 0].sample(n_per_class, random_state=3)])
        r2 = random.Random(7)
        for _, r in sample.iterrows():
            rows.append(dict(method=method, label=r.label, original=r.text,
                             augmented=augment_one(method, r.text, r2), **BLANK))
    pool = pd.read_csv(config.LLM_POOL)
    llm = pd.concat([pool[pool.y == 1].sample(n_llm_spam, random_state=7),
                     pool[pool.y == 0].sample(n_llm_ham, random_state=7)])
    for _, r in llm.iterrows():
        rows.append(dict(method="llm", label=r.label, original="", augmented=r.text, **BLANK))
    config.REVIEW.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.REVIEW / "augmentation_review.csv", index=False)
    return pd.DataFrame(stats)
