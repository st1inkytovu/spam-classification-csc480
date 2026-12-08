"""Import runs executed elsewhere (e.g. the DistilBERT GPU runs of the original flat
scripts) into results/. Only COMPLETE runs (exactly one row per evaluation set) are
copied, and each run's saved predictions must reproduce its stored confusion counts
on the current evaluation sets before anything is written.
"""
import os
import shutil

import numpy as np
import pandas as pd

from .. import config
from ..metrics import evaluate_predictions
from ..perturb import evaluation_sets


def import_runs(src_runs, src_preds, models=None):
    src = pd.read_csv(src_runs)
    if models:
        src = src[src.model.isin(models)]
    sets = evaluation_sets()
    names = [n for n, *_ in sets]
    have = set(pd.read_csv(config.RUNS_CSV).run_id) if config.RUNS_CSV.exists() else set()
    imported, skipped = [], []
    for rid, rows in src.groupby("run_id", sort=False):
        if rid in have:
            continue
        if sorted(rows.test_set) != sorted(names):
            skipped.append(rid)
            continue
        fname = rid.replace("|", "__") + ".npy"
        P = np.load(os.path.join(src_preds, fname))
        stored = rows.set_index("test_set")
        for i, (name, *_, df) in enumerate(sets):
            r = evaluate_predictions(df["y"], P[i])
            if any(stored.loc[name, k] != r[k] for k in ("tp", "fp", "fn", "tn")):
                raise ValueError(f"{rid}/{name}: predictions do not reproduce stored counts")
        os.makedirs(config.PREDS_DIR, exist_ok=True)
        shutil.copy(os.path.join(src_preds, fname), config.PREDS_DIR / fname)
        imported.append(rows[pd.read_csv(config.RUNS_CSV, nrows=0).columns])
    if imported:
        pd.concat(imported).to_csv(config.RUNS_CSV, mode="a", index=False, header=False)
    return len(imported), skipped
