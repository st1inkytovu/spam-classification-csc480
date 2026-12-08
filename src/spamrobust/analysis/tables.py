"""LaTeX tables for the report (report/tables/*.tex).

Units: F1, recall and their differences are on the 0-1 scale (3 decimals); FPR and
its differences are in percent / percentage points. Significance marks in bootstrap
tables: bold = Holm-adjusted p < 0.05 within that table; * = 95% CI excludes 0 but
does not survive Holm.
"""
import os

import numpy as np
import pandas as pd

from .. import config
from .figures import NAMES

COND_TEX = {"eda": "EDA", "llm": "LLM"}


def _cond(c):
    """Condition name as written in the report text."""
    return COND_TEX.get(c, c).replace("_", r"\_")
from .results import Results
from .stats import holm


def _num(x, fmt):
    """Format, never printing a negative zero."""
    s = format(x, fmt)
    return s.replace("-", "+", 1) if s.lstrip("-+").strip("0.") == "" and s.startswith("-") else s


def _fmt(mean, sd):
    if np.isnan(mean):
        return "--"
    if np.isnan(sd) or sd == 0:
        return f"{mean:.3f}"
    return f"{mean:.3f}\\,{{\\scriptsize$\\pm${sd:.3f}}}"


def _write(name, lines):
    os.makedirs(config.TABLES, exist_ok=True)
    (config.TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def _rule(lines, m, models):
    lines.append(r"\midrule" if m != models[-1] else r"\bottomrule")


def main_results(res: Results, conds=("none", "dup", "char", "eda", "llm")):
    L = [r"\begin{tabular}{llccccr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Spam F1 (mean $\pm$ s.d. over 3 seeds)} & FPR (\%) & \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
         r"Model & Data / aug. & Clean & Sub+space & Typo & Clean & $n_\text{train}$ \\", r"\midrule"]
    for m in res.models:
        first = True
        for s in config.TRAIN_SIZES:
            printed = False
            for cond in conds:
                if np.isnan(res.get(m, s, cond, "clean")):
                    continue
                cells = [_fmt(res.get(m, s, cond, p), res.get(m, s, cond, p, stat="std"))
                         for p in ["clean", "char_avg", "typo"]]
                cells.append(f"{res.get(m, s, cond, 'clean', 'false_positive_rate') * 100:.2f}")
                ntr = int(res.get(m, s, cond, "clean", "n_train"))
                L.append(f"{NAMES[m] if first else ''} & {s}\\% {_cond(cond)} & " + " & ".join(cells) + f" & {ntr} \\\\")
                first, printed = False, True
            if printed and s != config.TRAIN_SIZES[-1]:
                L.append(r"\cmidrule(lr){2-7}")
        _rule(L, m, res.models)
    L.append(r"\end{tabular}")
    _write("main_results", L)


def bootstrap_table(boot: pd.DataFrame, models, test, baseline, conds, name):
    """Delta pooled F1 (0-1 scale) with 95% CI; Holm adjustment over all cells of this table."""
    fam = boot[(boot.test == test) & (boot.baseline == baseline) & boot.condition.isin(conds) &
               boot.model.isin(models)].copy()
    fam["holm"] = holm(fam.p_boot.values) if len(fam) else []
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{$\Delta$F1 [95\% CI]} \\", r"\cmidrule(lr){3-5}",
         r"Model & Aug. & 10\% & 30\% & 100\% \\", r"\midrule"]
    for m in models:
        for k, cond in enumerate(conds):
            cells = []
            for s in config.TRAIN_SIZES:
                r = fam[(fam.model == m) & (fam["size"] == s) & (fam.condition == cond)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                v = (f"{_num(r.delta, '+.3f')} [{_num(r.ci_low, '+.3f')}, "
                     f"{_num(r.ci_high, '+.3f')}]")
                cells.append(f"\\textbf{{{v}}}" if r.holm else (v + "$^*$" if r.ci_excludes_0 else v))
            L.append(f"{NAMES[m] if k == 0 else ''} & {_cond(cond)} & " + " & ".join(cells) + r" \\")
        _rule(L, m, models)
    L.append(r"\end{tabular}")
    _write(name, L)
    return fam


def decomposition_table(dec: pd.DataFrame, models):
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{$\Delta$ recall} & \multicolumn{3}{c}{$\Delta$ FPR (percentage points)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Model & Aug. & 10\% & 30\% & 100\% & 10\% & 30\% & 100\% \\", r"\midrule"]
    for m in models:
        for k, cond in enumerate(["dup", "char", "eda", "llm"]):
            sub = dec[(dec.model == m) & (dec.condition == cond) & (dec.test == "char_avg")].set_index("size")
            if sub.empty:
                continue
            rec = [_num(sub.d_spam_recall.get(s, np.nan), "+.3f") for s in config.TRAIN_SIZES]
            fpr = [_num(sub.d_false_positive_rate.get(s, np.nan) * 100, "+.2f") for s in config.TRAIN_SIZES]
            L.append(f"{NAMES[m] if k == 0 else ''} & {_cond(cond)} & " + " & ".join(rec + fpr) + r" \\")
        _rule(L, m, models)
    L.append(r"\end{tabular}")
    _write("decomposition", L)


def cross_table_tex(tab: pd.DataFrame):
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Model (100\% data) & Training & Clean & Sub & Space & Typo \\", r"\midrule"]
    ms = [m for m in config.MODELS if m in tab.index.get_level_values(0)]
    for m in ms:
        first = True
        for cond in ["none", "char_sub", "char_space", "char"]:
            if (m, cond) not in tab.index:
                continue
            L.append(f"{NAMES[m] if first else ''} & {_cond(cond)} & " + " & ".join(f"{x:.3f}" for x in tab.loc[(m, cond)]) + r" \\")
            first = False
        _rule(L, m, ms)
    L.append(r"\end{tabular}")
    _write("cross_perturbation", L)


def near_dup_table(sens: pd.DataFrame, models):
    """Delta F1 vs none (0-1 scale), all test messages vs. messages without a training near-duplicate."""
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Sub+space: $\Delta$F1 all / filtered} & \multicolumn{3}{c}{Typo: $\Delta$F1 all / filtered} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Model & Aug. & 10\% & 30\% & 100\% & 10\% & 30\% & 100\% \\", r"\midrule"]
    for m in models:
        for k, cond in enumerate(["dup", "char", "eda", "llm"]):
            cells = []
            for test in ["char_avg", "typo"]:
                for s in config.TRAIN_SIZES:
                    r = sens[(sens.model == m) & (sens["size"] == s) & (sens.condition == cond) & (sens.test == test)]
                    cells.append("--" if r.empty else
                                 f"{_num(r.delta_vs_none_all.iloc[0], '+.3f')} / "
                                 f"{_num(r.delta_vs_none_no_near_dup.iloc[0], '+.3f')}")
            L.append(f"{NAMES[m] if k == 0 else ''} & {_cond(cond)} & " + " & ".join(cells) + r" \\")
        _rule(L, m, models)
    L.append(r"\end{tabular}")
    _write("near_dup_sensitivity", L)


def severity_table(path=config.SEVERITY_CSV):
    if not os.path.exists(path):
        return False
    sev = pd.read_csv(path)
    rates = config.SEVERITY_RATES
    L = [r"\begin{tabular}{lll" + "c" * (1 + 2 * len(rates)) + "}", r"\toprule",
         r" & & & & \multicolumn{" + str(len(rates)) + r"}{c}{Substitution, rate} & \multicolumn{" + str(len(rates))
         + r"}{c}{Spaces, rate} \\",
         r"Model & Data & Train & Clean & " + " & ".join(f"{r:g}" for r in rates) + " & "
         + " & ".join(f"{r:g}" for r in rates) + r" \\", r"\midrule"]
    for m in [m for m in config.MODELS if m in set(sev.model)]:
        for s in sorted(set(sev[sev.model == m]["size"])):
            for cond in ["none", "char"]:
                d = sev[(sev.model == m) & (sev["size"] == s) & (sev.condition == cond)]
                if d.empty:
                    continue
                vals = [d[d.perturbation == "clean"].spam_f1.iloc[0]]
                for kind in ["sub", "space"]:
                    vals += [d[(d.perturbation == kind) & np.isclose(d.rate, r)].spam_f1.iloc[0] for r in rates]
                L.append(f"{NAMES[m]} & {s}\\% & {_cond(cond)} & " + " & ".join(f"{v:.3f}" for v in vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    _write("severity", L)
    return True


def _timing_overrides(path=config.ROOT / "archive/v1_before_quote_fix/results/runs.csv"):
    """DistilBERT seconds from the first full run, made on the Apple M5 (24 GB) laptop.

    The v2 DistilBERT runs ran on a different machine, so their times are not comparable
    with the classical models (which ran on the M5). The v1 training sets differ from v2
    by two messages, which does not matter for timing.
    """
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    d = d[(d.model == "distilbert") & (d["size"] == 100)].drop_duplicates("run_id")
    return {("distilbert", c): t for c, t in d.groupby("condition").train_seconds.mean().items()}


def train_time(res: Results):
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Model (100\% data, seconds) & none & dup & char & eda & llm \\", r"\midrule"]
    over = _timing_overrides()
    for m in res.models:
        cells = []
        for cond in ["none", "dup", "char", "eda", "llm"]:
            t = over.get((m, cond), res.get(m, 100, cond, "clean", "train_seconds"))
            cells.append("--" if np.isnan(t) else f"{t:.1f}")
        L.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    _write("train_time", L)


# Ablation (100% data): start from a full pipeline and swap out one component per row.
ABLATIONS = [
    ("DistilBERT + char augmentation", [
        ("full pipeline", "distilbert", "char"),
        ("char aug.\\ removed", "distilbert", "none"),
        ("char aug.\\ $\\to$ duplicates (same size)", "distilbert", "dup"),
        ("ham copies not perturbed (spam only)", "distilbert", "char_spam"),
        ("mixed edits $\\to$ sub edits only", "distilbert", "char_sub"),
        ("mixed edits $\\to$ space edits only", "distilbert", "char_space"),
        ("char aug.\\ $\\to$ EDA", "distilbert", "eda"),
        ("char aug.\\ $\\to$ LLM data", "distilbert", "llm"),
        ("DistilBERT $\\to$ LR-word", "logreg", "char"),
    ]),
    ("LR-char (character n-grams)", [
        ("full pipeline (no augmentation)", "charlr", "none"),
        ("char n-grams $\\to$ word n-grams (LR-word)", "logreg", "none"),
        ("+ char augmentation", "charlr", "char"),
    ]),
]


def ablation_table(res: Results, size=100):
    """Spam F1 (mean over seeds) per ablation row and the sub+space change vs. the block's first row."""
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Configuration (100\% data) & Clean & Sub+space & Typo & $\Delta$ sub+space \\", r"\midrule"]
    for b, (title, rows) in enumerate(ABLATIONS):
        L.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        ref = res.get(rows[0][1], size, rows[0][2], "char_avg")
        for k, (label, m, cond) in enumerate(rows):
            vals = [res.get(m, size, cond, p) for p in ["clean", "char_avg", "typo"]]
            delta = "--" if k == 0 else _num(vals[1] - ref, "+.3f")
            L.append(f"\\quad {label} & " + " & ".join("--" if np.isnan(v) else f"{v:.3f}" for v in vals)
                     + f" & {delta} \\\\")
        L.append(r"\midrule" if b < len(ABLATIONS) - 1 else r"\bottomrule")
    L.append(r"\end{tabular}")
    _write("ablation", L)
