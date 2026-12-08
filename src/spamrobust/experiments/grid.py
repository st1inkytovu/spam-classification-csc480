"""Main experiment grid (steps 6-7).

For every (model, size, condition, seed): build the training set, train with the
fixed BEST_PARAMS, predict the clean test set and all 9 perturbed copies, and
append one row per test set to results/runs.csv. Per-message predictions are saved
as results/preds/<model>__<size>__<condition>__<seed>.npy with shape
(10 test sets, 1034 messages), rows in perturb.TEST_SET_ORDER. Finished runs are
skipped, so the grid can be stopped and resumed.
"""
import os

import numpy as np
import pandas as pd

from .. import config
from ..augment import build_training_set
from ..metrics import evaluate_predictions
from ..models import fit
from ..perturb import evaluation_sets


def run_id(model, size, condition, seed):
    return f"{model}|{size}|{condition}|{seed}"


def pred_path(model, size, condition, seed):
    return config.PREDS_DIR / f"{model}__{size}__{condition}__{seed}.npy"


def run_one(model, size, condition, seed, sets):
    """Train once, evaluate on every test set; returns (rows, prediction matrix)."""
    train = build_training_set(size, condition, seed)
    predict, secs = fit(model, train["text"], train["y"], seed=seed)
    preds = np.stack([np.asarray(predict(df["text"])) for *_, df in sets]).astype(np.int8)
    rows = []
    for (name, kind, tseed, df), p in zip(sets, preds):
        r = evaluate_predictions(df["y"], p)
        r.update(run_id=run_id(model, size, condition, seed), model=model, size=size,
                 condition=condition, seed=seed, test_set=name, perturbation=kind, test_seed=tseed,
                 n_train=len(train), n_synthetic=int(train["synthetic"].sum()),
                 train_seconds=round(secs, 3))
        rows.append(r)
    return rows, preds


def run_grid(models, sizes=config.TRAIN_SIZES, conditions=config.ALL_CONDITIONS,
             seeds=config.TRAIN_SEEDS, out=config.RUNS_CSV, pred_dir=config.PREDS_DIR):
    os.makedirs(pred_dir, exist_ok=True)
    sets = evaluation_sets()
    done = set(pd.read_csv(out)["run_id"]) if os.path.exists(out) else set()
    for model in models:
        for size in sizes:
            for condition in conditions:
                for seed in seeds:
                    rid = run_id(model, size, condition, seed)
                    if rid in done:
                        continue
                    rows, preds = run_one(model, size, condition, seed, sets)
                    np.save(os.path.join(pred_dir, os.path.basename(pred_path(model, size, condition, seed))), preds)
                    pd.DataFrame(rows).to_csv(out, mode="a", index=False, header=not os.path.exists(out))
                    print(f"{rid:28s} clean F1={rows[0]['spam_f1']:.3f} "
                          f"perturbed F1={np.mean([r['spam_f1'] for r in rows[1:]]):.3f}", flush=True)
