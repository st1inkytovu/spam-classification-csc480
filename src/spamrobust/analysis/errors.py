"""Error analysis: which spam evades a model under perturbation, and does char
augmentation recover it? (100% training data, training seed 0, first perturbed copy.)"""
import numpy as np
import pandas as pd

from .. import config
from ..data import load_splits
from ..perturb import TEST_SET_ORDER, load_perturbed_tests
from .figures import NAMES
from .results import Results, load_preds


def flip_counts(res: Results) -> pd.DataFrame:
    _, _, test = load_splits()
    spam = test["y"].values == 1
    rows = []
    for m in res.models:
        base, aug = load_preds(m, 100, "none"), load_preds(m, 100, "char")
        if base is None or aug is None:
            continue
        b, a = base[0], aug[0]
        for kind in config.PERTURB_KINDS:
            i = TEST_SET_ORDER.index((kind, config.TEST_PERTURB_SEEDS[0]))
            evaded = spam & (b[0] == 1) & (b[i] == 0)
            rows.append(dict(
                model=m, perturbation=kind,
                spam_evaded_baseline=int(evaded.sum()),
                of_which_caught_by_char_aug=int((evaded & (a[i] == 1)).sum()),
                spam_evaded_char_aug=int((spam & (a[0] == 1) & (a[i] == 0)).sum()),
                ham_newly_flagged_baseline=int((~spam & (b[0] == 0) & (b[i] == 1)).sum()),
                ham_newly_flagged_char_aug=int((~spam & (a[0] == 0) & (a[i] == 1)).sum()),
            ))
    return pd.DataFrame(rows)


def write_report(res: Results, flips: pd.DataFrame, out=config.RESULTS / "error_analysis.md"):
    _, _, test = load_splits()
    y = test["y"].values
    pert = load_perturbed_tests()
    s0 = config.TEST_PERTURB_SEEDS[0]
    lines = [f"# Error analysis (100% training data, training seed 0, perturbed copy seed {s0})\n",
             f"Counts (test set: {int(y.sum())} spam, {int((y == 0).sum())} ham):\n", flips.to_markdown(index=False), ""]
    for m in res.models:
        base, aug = load_preds(m, 100, "none"), load_preds(m, 100, "char")
        if base is None or aug is None:
            continue
        for kind in ("sub", "space"):
            i = TEST_SET_ORDER.index((kind, s0))
            evaded = np.where((y == 1) & (base[0][0] == 1) & (base[0][i] == 0))[0]
            lines.append(f"\n## {NAMES[m]}, `{kind}`: spam caught clean but missed perturbed (baseline)\n")
            for j in evaded[:4]:
                tag = "caught by char-aug model" if aug[0][i][j] == 1 else "also missed by char-aug model"
                lines += [f"- clean: {test.text.iloc[j][:150]}",
                          f"  - perturbed: {pert[(kind, s0)].text.iloc[j][:150]}", f"  - {tag}"]
    preds = {m: load_preds(m, 100, "none") for m in res.models}
    preds = {m: p for m, p in preds.items() if p is not None}
    miss = np.all([p[0][0] == 0 for p in preds.values()], axis=0) & (y == 1)
    lines.append("\n## Clean-test spam missed by every baseline model\n")
    lines += [f"- {test.text.iloc[j][:160]}" for j in np.where(miss)[0]]
    flagged = np.sum([p[0][0] == 1 for p in preds.values()], axis=0)
    lines.append("\n## Clean-test ham flagged as spam by at least two baseline models\n")
    lines += [f"- ({int(flagged[j])} models) {test.text.iloc[j][:160]}" for j in np.where((flagged >= 2) & (y == 0))[0]]
    out.write_text("\n".join(lines) + "\n")
