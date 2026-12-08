"""Every number cited in the prose of report/main.tex, computed from the result files.

    python report/cited_numbers.py [results_dir] [runs_csv]

Each line is `key: value  -- where it appears in the report`. F1 values and differences are on
the 0-1 scale; FPR in percent. `*` after a bootstrap delta = Holm-significant in its table.
Run it after `make analyze` and update the prose wherever a value changed.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
RUNS = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "runs.csv"

S = pd.read_csv(R / "summary.csv")
H = pd.read_csv(R / "bootstrap_tables_holm.csv")
D = pd.read_csv(R / "decomposition.csv")
N = pd.read_csv(R / "near_dup_sensitivity.csv")
V = pd.read_csv(R / "severity.csv")
C = pd.read_csv(R / "cross_perturbation.csv").set_index(["model", "condition"])
E = pd.read_csv(R / "error_flips.csv").set_index(["model", "perturbation"])
J = json.loads((R / "near_dup_counts.json").read_text())
RUN = pd.read_csv(RUNS)
WORD = ["logreg", "svm"]
SIZES = [10, 30, 100]


def f(m, s, c, p, col="spam_f1_mean"):
    return S[(S.model == m) & (S["size"] == s) & (S.condition == c) & (S.perturbation == p)][col].iloc[0]


def boot(m, s, c, base, test, table):
    r = H[(H.model == m) & (H["size"] == s) & (H.condition == c) & (H.baseline == base) & (H.test == test)
          & (H.table == table)].iloc[0]
    return r.delta, bool(r.holm)


def bs(m, s, c, base="none", test="char_avg", table="bootstrap_perturbed"):
    d, h = boot(m, s, c, base, test, table)
    return f"{d:+.3f}{'*' if h else ''}"


def loss(m, s, p="char_avg"):
    return f(m, s, "none", "clean") - f(m, s, "none", p)


def sev(m, s, c, kind, rate):
    return V[(V.model == m) & (V["size"] == s) & (V.condition == c) & (V.perturbation == kind)
             & ((V.rate - rate).abs() < 1e-9)].spam_f1.iloc[0]


def dec(m, s, c, col, test="char_avg"):
    return D[(D.model == m) & (D["size"] == s) & (D.condition == c) & (D.test == test)][col].iloc[0]


out = []


def show(key, val, where):
    out.append(f"{key:34s} {val}   -- {where}")


# abstract / effect of perturbations
show("word max loss (sub+space)", f"{max(loss(m, s) for m in WORD for s in SIZES):.3f}", "abstract")
show("DB loss 10/30/100", " ".join(f"{loss('distilbert', s):.3f}" for s in SIZES), "abstract, 4.2")
show("LR-word loss 10 / 100", f"{loss('logreg', 10):.3f} / {loss('logreg', 100):.3f}", "4.2")
show("SVM-word loss 10/30/100", " ".join(f"{loss('svm', s):.3f}" for s in SIZES), "4.2 (shrinks?)")
show("LR-char max loss", f"{max(loss('charlr', s) for s in SIZES):.3f}", "4.2")
show("DB max typo loss", f"{max(loss('distilbert', s, 'typo') for s in SIZES):.3f}", "4.2")
# clean
show("clean F1 100 none LRw/SVM/LRc/DB",
     " ".join(f"{f(m, 100, 'none', 'clean'):.3f}" for m in ["logreg", "svm", "charlr", "distilbert"])
     + f"  DB sd {f('distilbert', 100, 'none', 'clean', 'spam_f1_std'):.3f}", "4.1")
seeds = RUN[(RUN.model == "distilbert") & (RUN["size"] == 100) & (RUN.condition == "none") & (RUN.test_set == "clean")]
show("DB clean seeds 100 none", f"{seeds.spam_f1.min():.3f}-{seeds.spam_f1.max():.3f}", "4.1 (Colab 0.957)")
show("DB FPR 100 none clean -> sub", f"{f('distilbert', 100, 'none', 'clean', 'false_positive_rate_mean') * 100:.2f}% -> "
     f"{f('distilbert', 100, 'none', 'sub', 'false_positive_rate_mean') * 100:.2f}%", "4.2")
show("DB recall 100 none space", f"{f('distilbert', 100, 'none', 'space', 'spam_recall_mean'):.3f}", "4.2")
# severity
show("sev rate1 space 100 none SVM/LRw", f"{sev('svm', 100, 'none', 'space', 1.0):.3f} / {sev('logreg', 100, 'none', 'space', 1.0):.3f}", "4.2, 4.3")
show("sev LR-char 100 min", f"{V[(V.model == 'charlr') & (V['size'] == 100)].spam_f1.min():.4f}", "4.2 (>=0.94)")
show("sev DB 100 sub rate1 none/char", f"{sev('distilbert', 100, 'none', 'sub', 1.0):.3f} / {sev('distilbert', 100, 'char', 'sub', 1.0):.3f}", "4.2")
show("sev SVM 100 char space rate1", f"{sev('svm', 100, 'char', 'space', 1.0):.3f}", "4.3")
# augmentation: DistilBERT
show("DB char vs none 10/30/100", " ".join(bs("distilbert", s, "char") for s in SIZES), "abstract, 4.3")
show("DB char FPR char_avg 10/30/100", " ".join(f"{f('distilbert', s, 'char', 'char_avg', 'false_positive_rate_mean') * 100:.2f}%" for s in SIZES), "4.3")
show("DB sd char_avg 30 none -> char", f"{f('distilbert', 30, 'none', 'char_avg', 'spam_f1_std'):.3f} -> {f('distilbert', 30, 'char', 'char_avg', 'spam_f1_std'):.3f}", "4.3")
show("DB sd char_avg none 10/30/100", " ".join(f"{f('distilbert', s, 'none', 'char_avg', 'spam_f1_std'):.3f}" for s in SIZES), "discussion (least stable)")
show("DB 100 char: char_avg / clean", f"{f('distilbert', 100, 'char', 'char_avg'):.3f} / {f('distilbert', 100, 'char', 'clean'):.3f}", "4.3")
show("DB eda vs none 10/30/100", " ".join(bs("distilbert", s, "eda") for s in SIZES), "4.3")
show("DB llm vs none 10/30/100", " ".join(bs("distilbert", s, "llm") for s in SIZES), "4.3")
show("DB d_FPR eda,llm 10/30 (pp)", " ".join(f"{dec('distilbert', s, c, 'd_false_positive_rate') * 100:+.1f}" for c in ["eda", "llm"] for s in [10, 30]), "4.3")
# augmentation: word models
for m in WORD:
    for c in ["char", "eda", "llm", "dup"]:
        show(f"{m} {c} vs none", " ".join(bs(m, s, c) for s in SIZES), "4.3")
show("word llm 10% clean vs none", " ".join(bs(m, 10, "llm", test="clean", table="bootstrap_clean") for m in WORD), "4.3 (similar on clean)")
show("charlr max |delta| vs none", f"{max(abs(boot('charlr', s, c, 'none', 'char_avg', 'bootstrap_perturbed')[0]) for s in SIZES for c in ['dup', 'char', 'eda', 'llm']):.3f}", "4.3")
show("classical dup max |delta|", f"{max(abs(boot(m, s, 'dup', 'none', 'char_avg', 'bootstrap_perturbed')[0]) for m in ['logreg', 'svm', 'charlr'] for s in SIZES):.3f}", "4.4")
# duplication control
show("DB dup vs none 10/30/100", " ".join(bs("distilbert", s, "dup") for s in SIZES), "4.4")
show("DB dup d_FPR 10 (pp)", f"{dec('distilbert', 10, 'dup', 'd_false_positive_rate') * 100:+.1f}", "4.4")
show("DB char vs dup 10/30/100", " ".join(bs("distilbert", s, "char", "dup", table="bootstrap_perturbed_vs_dup") for s in SIZES), "4.4")
show("DB eda vs dup 10/30/100", " ".join(bs("distilbert", s, "eda", "dup", table="bootstrap_perturbed_vs_dup") for s in SIZES), "4.4")
show("LRw 100 clean char vs none / dup vs none", f"{bs('logreg', 100, 'char', test='clean', table='bootstrap_clean')} / {bs('logreg', 100, 'dup', test='clean', table='bootstrap_clean')}", "4.4")
sig = H[(H.table == "bootstrap_clean_vs_dup") & H.holm]
show("clean vs dup Holm-significant", "; ".join(f"{r.model} {r['size']} {r.condition} {r.delta:+.3f}" for _, r in sig.iterrows()) or "none", "4.4")
# transfer
show("DB char typo 10/30/100", " ".join(bs("distilbert", s, "char", test="typo", table="bootstrap_typo") for s in SIZES), "4.5")
show("DB eda typo 10/30/100", " ".join(bs("distilbert", s, "eda", test="typo", table="bootstrap_typo") for s in SIZES), "4.5")
show("DB llm typo 10/30/100", " ".join(bs("distilbert", s, "llm", test="typo", table="bootstrap_typo") for s in SIZES), "4.5")
r = H[(H.model == "distilbert") & (H["size"] == 10) & (H.condition.isin(["eda", "llm"])) & (H.test == "typo") & (H.table == "bootstrap_typo")]
show("DB eda/llm typo 10 seed deltas", " | ".join(r.seed_deltas), "4.5 (one seed?)")
sig = H[(H.table == "bootstrap_typo") & H.holm]
show("typo Holm-significant", "; ".join(f"{q.model} {q['size']} {q.condition} {q.delta:+.3f}" for _, q in sig.iterrows()), "4.5")
show("cross DB space-only: space / sub", f"{C.loc[('distilbert', 'char_space'), 'space']:.3f} / {C.loc[('distilbert', 'char_space'), 'sub']:.3f}", "4.5")
show("cross DB sub-only: sub / space", f"{C.loc[('distilbert', 'char_sub'), 'sub']:.3f} / {C.loc[('distilbert', 'char_sub'), 'space']:.3f}", "4.5")
show("cross DB none: sub / space", f"{C.loc[('distilbert', 'none'), 'sub']:.3f} / {C.loc[('distilbert', 'none'), 'space']:.3f}", "4.5")
show("cross DB both: sub / space", f"{C.loc[('distilbert', 'char'), 'sub']:.3f} / {C.loc[('distilbert', 'char'), 'space']:.3f}", "4.5")
cl = max(abs(C.loc[(m, c)] - C.loc[(m, "none")]).max() for m in ["logreg", "svm", "charlr"] for c in ["char_sub", "char_space", "char"])
show("cross classical max |diff vs none|", f"{cl:.3f}", "4.5 (within 0.02)")
show("DB 100 char_spam char_avg / sub FPR", f"{f('distilbert', 100, 'char_spam', 'char_avg'):.3f} / {f('distilbert', 100, 'char_spam', 'sub', 'false_positive_rate_mean') * 100:.1f}%", "5 (ablation)")
# errors, near-duplicates
e = E.loc[("distilbert", "space")]
show("DB space: evaded / caught by char / char evaded", f"{e.spam_evaded_baseline} / {e.of_which_caught_by_char_aug} / {e.spam_evaded_char_aug}", "4.6")
show("near-dup test msgs (spam)", f"{J['n_near']} ({J['n_near_spam']})", "4.6")
cn = N[N.test == "clean"]
show("clean F1 drop w/o near-dups", f"{(cn.f1_all - cn.f1_no_near_dup).min():.3f}-{(cn.f1_all - cn.f1_no_near_dup).max():.3f}", "4.6")
eff = N[(N.condition != "none") & N.test.isin(["char_avg", "typo"])]
flip = eff[(eff.delta_vs_none_all > 0) != (eff.delta_vs_none_no_near_dup > 0)]
show("effects / sign flips / max |flip|", f"{len(eff)} / {len(flip)} / {flip.delta_vs_none_all.abs().max():.4f}", "4.6")
# data
tr = pd.read_csv(ROOT / "data/splits/train.csv")
show("n_train 100 / 10 / 30", f"{len(tr)} / {len(pd.read_csv(ROOT / 'data/splits/train_10pct.csv'))} / {len(pd.read_csv(ROOT / 'data/splits/train_30pct.csv'))}", "3 (data)")
print("\n".join(out))
