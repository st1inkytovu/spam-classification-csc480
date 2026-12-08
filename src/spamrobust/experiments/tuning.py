"""Hyperparameter tuning on the validation set (step 3) and the one-off clean test (step 4).

Tuning never reads the test set. The selection criterion is validation spam F1
(ties: first in grid order). The chosen values are recorded in config.BEST_PARAMS.
"""
import itertools
import json

from .. import config
from ..data import load_splits
from ..metrics import evaluate_predictions
from ..models import fit


def grid(model_name):
    if model_name == "distilbert":
        g = config.DISTILBERT_GRID
        return [dict(lr=lr, epochs=e, batch_size=b)
                for lr, e, b in itertools.product(g["lr"], g["epochs"], g["batch_size"])]
    return [dict(C=C) for C in config.C_GRID]


def tune(model_name, out=None):
    train, val, _ = load_splits()          # the test split is not used
    results = []
    for params in grid(model_name):
        predict, secs = fit(model_name, train["text"], train["y"], seed=config.SPLIT_SEED, **params)
        scores = evaluate_predictions(val["y"], predict(val["text"]))
        scores.update(params, train_seconds=round(secs, 3))
        results.append(scores)
        print(params, "val spam F1 = %.3f" % scores["spam_f1"], flush=True)
    best = max(results, key=lambda r: r["spam_f1"])
    out = out or config.TUNING_DIR / f"{model_name}_tuning_rerun.json"
    with open(out, "w") as f:
        json.dump({"best": best, "all_results": results}, f, indent=2)
    return best


def final_test(split="test", models=("logreg", "svm", "charlr", "distilbert")):
    """Train each model on train.csv with BEST_PARAMS; score once on `split`."""
    train, val, test = load_splits()
    target = test if split == "test" else val
    results = {}
    for m in models:
        predict, secs = fit(m, train["text"], train["y"], seed=config.SPLIT_SEED)
        results[m] = evaluate_predictions(target["y"], predict(target["text"]))
        results[m]["train_seconds"] = round(secs, 2)
        print(m, "spam F1 = %.3f" % results[m]["spam_f1"], flush=True)
    out = config.TUNING_DIR / f"clean_{split}_results_rerun.json"
    with open(out, "w") as f:
        json.dump({"best_settings": {m: config.BEST_PARAMS[m] for m in models}, "results": results}, f, indent=2)
    return results
