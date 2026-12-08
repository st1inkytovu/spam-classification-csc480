"""Pins results/runs.csv to the code: re-running one configuration per classical model
must reproduce the stored rows exactly (classical models are deterministic)."""
import numpy as np
import pandas as pd
import pytest

from spamrobust import config
from spamrobust.experiments.grid import run_one
from spamrobust.perturb import evaluation_sets


@pytest.mark.parametrize("model,size,cond,seed", [("logreg", 10, "char", 1), ("svm", 30, "llm", 2),
                                                   ("charlr", 10, "eda", 0)])
def test_stored_runs_reproduce(model, size, cond, seed):
    if not config.RUNS_CSV.exists():
        pytest.skip("no results yet")
    rows, preds = run_one(model, size, cond, seed, evaluation_sets())
    stored = pd.read_csv(config.RUNS_CSV)
    stored = stored[stored.run_id == f"{model}|{size}|{cond}|{seed}"].set_index("test_set")
    for r in rows:
        for m in ["tp", "fp", "fn", "tn"]:
            assert stored.loc[r["test_set"], m] == r[m]
    assert np.array_equal(np.load(config.PREDS_DIR / f"{model}__{size}__{cond}__{seed}.npy"), preds)


def test_prediction_rows_match_run_rows():
    """Row i of every saved prediction array must reproduce the confusion counts stored for
    test set i in runs.csv (pins the .npy row order to TEST_SET_ORDER)."""
    from spamrobust.metrics import evaluate_predictions
    from spamrobust.perturb import TEST_SET_ORDER
    if not config.RUNS_CSV.exists():
        pytest.skip("no results yet")
    runs = pd.read_csv(config.RUNS_CSV)
    sets = evaluation_sets()
    names = [n for n, *_ in sets]
    assert [(k, s) for _, k, s, _ in sets] == TEST_SET_ORDER
    for rid in runs.run_id.unique()[::17]:          # every 17th run keeps the test fast
        m, size, cond, seed = rid.split("|")
        P = np.load(config.PREDS_DIR / f"{m}__{size}__{cond}__{seed}.npy")
        stored = runs[runs.run_id == rid].set_index("test_set")
        for i, (name, *_, df) in enumerate(sets):
            r = evaluate_predictions(df["y"], P[i])
            assert stored.loc[name, "tp"] == r["tp"] and stored.loc[name, "fp"] == r["fp"], (rid, name)
    assert set(names) == set(runs.test_set)


def test_results_load_rejects_incomplete_runs(tmp_path):
    from spamrobust.analysis.results import Results
    runs = pd.read_csv(config.RUNS_CSV)
    first = runs.run_id.iloc[0]
    runs[~((runs.run_id == first) & (runs.test_set == "typo_s1003"))].to_csv(tmp_path / "r.csv", index=False)
    with pytest.raises(ValueError):
        Results.load(tmp_path / "r.csv")
