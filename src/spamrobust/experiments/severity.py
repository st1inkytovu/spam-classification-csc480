"""Supplementary perturbation-severity sweep.

The main grid perturbs 30% of eligible words. Here the rate varies over
config.SEVERITY_RATES for 'sub' and 'space', comparing `none` against `char`
training (training seed 0). Training data and hyperparameters are identical to the
main grid; only the test-time rate changes. Output: results/severity.csv.
"""
import os

import numpy as np
import pandas as pd

from .. import config
from ..augment import build_training_set
from ..data import load_splits
from ..metrics import evaluate_predictions
from ..models import fit
from ..perturb import perturb_frame


def severity_sets():
    _, _, test = load_splits()
    sets = [("clean", 0.0, test)]
    for kind in ["sub", "space"]:
        for rate in config.SEVERITY_RATES:
            sets.append((kind, rate, perturb_frame(test, kind, seed=config.SEVERITY_SEED, rate=rate)))
    return sets


def run_severity(models, sizes=(10, 100), out=config.SEVERITY_CSV):
    sets = severity_sets()
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["model", "size", "condition"])
    for m in models:
        for size in sizes:
            for cond in ["none", "char"]:
                if ((done.model == m) & (done["size"] == size) & (done.condition == cond)).any():
                    continue
                train = build_training_set(size, cond, seed=0)
                predict, _ = fit(m, train["text"], train["y"], seed=0)
                rows = []
                for kind, rate, df in sets:
                    r = evaluate_predictions(df["y"], np.asarray(predict(df["text"])))
                    r.update(model=m, size=size, condition=cond, perturbation=kind, rate=rate)
                    rows.append(r)
                pd.DataFrame(rows).to_csv(out, mode="a", index=False, header=not os.path.exists(out))
                print(m, size, cond, "done", flush=True)
