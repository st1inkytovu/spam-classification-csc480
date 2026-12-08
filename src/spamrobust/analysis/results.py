"""Loading and aggregating results/runs.csv and the saved predictions.

Aggregation rule (used everywhere): for each training run, average the metric over
the 3 perturbed copies of a perturbation type; `char_avg` is the mean of the `sub`
and `space` averages (the headline perturbed score). Mean and sample std are then
taken over training seeds.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from ..perturb import TEST_SET_ORDER

METRICS = ["spam_f1", "spam_precision", "spam_recall", "false_positive_rate"]


def per_seed_table(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "size", "condition", "seed", "perturbation"]
    per_seed = runs.groupby(keys)[METRICS + ["train_seconds", "n_train", "n_synthetic"]].mean().reset_index()
    pert = (per_seed[per_seed.perturbation.isin(["sub", "space"])]
            .groupby(["model", "size", "condition", "seed"])[METRICS].mean().reset_index())
    pert["perturbation"] = "char_avg"
    return pd.concat([per_seed, pert], ignore_index=True)


def summary_table(per_seed: pd.DataFrame) -> pd.DataFrame:
    return per_seed.groupby(["model", "size", "condition", "perturbation"]).agg(
        **{f"{m}_mean": (m, "mean") for m in METRICS},
        **{f"{m}_std": (m, "std") for m in METRICS},
        train_seconds=("train_seconds", "mean"), n_train=("n_train", "first"),
        n_synthetic=("n_synthetic", "first"), n_seeds=("seed", "nunique")).reset_index()


@dataclass
class Results:
    runs: pd.DataFrame
    per_seed: pd.DataFrame
    summary: pd.DataFrame
    models: list

    @classmethod
    def load(cls, path=config.RUNS_CSV):
        runs = pd.read_csv(path)
        n_sets = len(TEST_SET_ORDER)
        counts = runs.groupby("run_id").test_set.agg(["size", "nunique"])
        bad = counts[(counts["size"] != n_sets) | (counts["nunique"] != n_sets)]
        if len(bad):
            raise ValueError(f"incomplete or duplicated runs in {path}: {list(bad.index)[:5]}")
        per_seed = per_seed_table(runs)
        models = [m for m in config.MODELS if m in set(runs.model)]
        return cls(runs, per_seed, summary_table(per_seed), models)

    def get(self, model, size, cond, pert, metric="spam_f1", stat="mean"):
        """One cell of the summary; NaN if the run does not exist."""
        s = self.summary
        r = s[(s.model == model) & (s["size"] == size) & (s.condition == cond) & (s.perturbation == pert)]
        if r.empty:
            return np.nan
        col = f"{metric}_{stat}" if metric in METRICS else metric
        return float(r[col].iloc[0])


def load_preds(model, size, cond, pred_dir=config.PREDS_DIR):
    """Stacked predictions (n_seeds, 10 test sets, n_messages), or None if no run exists.

    Seeds are loaded in config.TRAIN_SEEDS order and only while consecutive, so two
    conditions compared by index always pair the same seeds.
    """
    out = []
    for seed in config.TRAIN_SEEDS:
        p = os.path.join(pred_dir, f"{model}__{size}__{cond}__{seed}.npy")
        if not os.path.exists(p):
            break
        out.append(np.load(p))
    return np.stack(out) if out else None
