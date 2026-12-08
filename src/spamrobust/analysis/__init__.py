"""Step 8: every number, table and figure in the report is produced by `run_all`."""
import json
import warnings

import pandas as pd

from .. import config
from . import errors, figures, stats, tables
from .results import Results


def run_all():
    res = Results.load()
    res.summary.to_csv(config.RESULTS / "summary.csv", index=False)

    boot = stats.paired_bootstrap(res)
    boot.to_csv(config.RESULTS / "bootstrap.csv", index=False)
    dec = stats.decomposition(res)
    dec.to_csv(config.RESULTS / "decomposition.csv", index=False)
    cross = stats.cross_table(res)
    cross.to_csv(config.RESULTS / "cross_perturbation.csv")
    sens = stats.near_dup_sensitivity(res)
    sens.to_csv(config.RESULTS / "near_dup_sensitivity.csv", index=False)
    (config.RESULTS / "near_dup_counts.json").write_text(json.dumps(sens.attrs, indent=2))
    flips = errors.flip_counts(res)
    flips.to_csv(config.RESULTS / "error_flips.csv", index=False)
    errors.write_report(res, flips)

    figures.learning_curves(res)
    figures.robustness_gap(res)
    figures.cross_perturbation(cross)
    if not config.SEVERITY_CSV.exists():
        warnings.warn("results/severity.csv missing: severity figure and table skipped")
    figures.severity()

    tables.main_results(res)
    families = []
    for test, base, conds, name in [
        ("char_avg", "none", ["dup", "char", "eda", "llm"], "bootstrap_perturbed"),
        ("clean", "none", ["dup", "char", "eda", "llm"], "bootstrap_clean"),
        ("typo", "none", ["dup", "char", "eda", "llm"], "bootstrap_typo"),
        ("char_avg", "dup", ["char", "eda"], "bootstrap_perturbed_vs_dup"),
        ("clean", "dup", ["char", "eda"], "bootstrap_clean_vs_dup"),
        ("typo", "dup", ["char", "eda"], "bootstrap_typo_vs_dup"),
    ]:
        families.append(tables.bootstrap_table(boot, res.models, test, base, conds, name).assign(table=name))
    pd.concat(families).to_csv(config.RESULTS / "bootstrap_tables_holm.csv", index=False)
    tables.decomposition_table(dec, res.models)
    tables.cross_table_tex(cross)
    tables.near_dup_table(sens, res.models)
    tables.severity_table()
    tables.train_time(res)
    tables.ablation_table(res)
    return res, boot, dec, cross, flips, sens
