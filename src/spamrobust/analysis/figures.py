"""Report figures (PDF + PNG in figures/). Colours: fixed categorical slots, plus markers."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from .results import Results

NAMES = {"logreg": "LR-word", "svm": "SVM-word", "charlr": "LR-char", "distilbert": "DistilBERT"}
COND_NAMES = {"none": "No augmentation", "dup": "Duplication control", "char": "Char augmentation",
              "eda": "EDA", "llm": "LLM data"}
COLORS = {"none": "#257de0", "char": "#f47230", "eda": "#00b894", "llm": "#f2a600", "dup": "#888888"}
MARKERS = {"none": "o", "char": "s", "eda": "^", "llm": "D", "dup": "x"}
MAIN = ["none", "char", "eda", "llm"]


def _style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def _save(fig, name):
    os.makedirs(config.FIGURES, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(config.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def learning_curves(res: Results):
    rows = [("clean", "Clean F1"), ("char_avg", "Sub + space F1"), ("typo", "Typo F1 (unseen)")]
    sizes = config.TRAIN_SIZES
    fig, axes = plt.subplots(len(rows), len(res.models), figsize=(1.75 * len(res.models), 4.1),
                             sharex=True, sharey="row", squeeze=False)
    for c, m in enumerate(res.models):
        for r, (pert, label) in enumerate(rows):
            ax = axes[r, c]
            for cond in MAIN:
                ys = [res.get(m, s, cond, pert) for s in sizes]
                es = [res.get(m, s, cond, pert, stat="std") for s in sizes]
                ax.errorbar(sizes, ys, yerr=[0 if np.isnan(e) else e for e in es], color=COLORS[cond],
                            marker=MARKERS[cond], markersize=3.5, lw=1.4, capsize=2, label=COND_NAMES[cond])
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(sizes)
            ax.set_xticklabels([f"{s}%\n({int(res.get(m, s, 'none', 'clean', 'n_train'))})" for s in sizes], fontsize=6.5)
            ax.tick_params(axis="y", labelsize=7)
            _style(ax)
            if r == 0:
                ax.set_title(NAMES[m], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("Real training data", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=0.4)
    _save(fig, "learning_curves")


def robustness_gap(res: Results):
    """Bar chart of clean F1 minus perturbed (sub+space) F1, per seed then mean +- std."""
    fig, axes = plt.subplots(1, len(res.models), figsize=(3.1 * len(res.models), 2.9), sharey=True, squeeze=False)
    width = 0.2
    ps = res.per_seed
    for c, m in enumerate(res.models):
        ax = axes[0, c]
        for k, cond in enumerate(MAIN):
            gaps, errs = [], []
            for s in config.TRAIN_SIZES:
                d = ps[(ps.model == m) & (ps["size"] == s) & (ps.condition == cond)]
                if d.empty:
                    gaps.append(np.nan); errs.append(0); continue
                piv = d.pivot_table(index="seed", columns="perturbation", values="spam_f1")
                g = piv["clean"] - piv["char_avg"]
                gaps.append(g.mean()); errs.append(g.std() if len(g) > 1 else 0)
            x = np.arange(len(config.TRAIN_SIZES)) + (k - 1.5) * width
            ax.bar(x, gaps, width * 0.9, yerr=errs, color=COLORS[cond], label=COND_NAMES[cond],
                   error_kw=dict(lw=1, capsize=2))
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(config.TRAIN_SIZES)))
        ax.set_xticklabels(["10%", "30%", "100%"], fontsize=8)
        ax.set_title(NAMES[m], fontsize=10)
        _style(ax)
        ax.grid(False, axis="x")
    axes[0, 0].set_ylabel("F1 drop: clean − perturbed", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    _save(fig, "robustness_gap")


def cross_perturbation(tab: pd.DataFrame):
    ms = [m for m in config.MODELS if m in tab.index.get_level_values(0)]
    order = ["none", "char_sub", "char_space", "char"]
    labels = ["train: sub", "train: space", "train: both"]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.1 * len(ms), 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        t = tab.loc[m].reindex(order)
        delta = (t - t.loc["none"]).iloc[1:]
        ax.imshow(delta.values, cmap="RdBu", vmin=-0.03, vmax=0.03, aspect="auto")
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                v = delta.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8, color="#191919")
        ax.set_xticks(range(4)); ax.set_xticklabels(["clean", "sub", "space", "typo"], fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(NAMES[m], fontsize=10)
        ax.set_xlabel("test perturbation", fontsize=8)
    fig.suptitle("Change in spam F1 vs. no augmentation, 100% training data", fontsize=9, y=1.03)
    fig.tight_layout()
    _save(fig, "cross_perturbation")


def severity(path=config.SEVERITY_CSV):
    if not os.path.exists(path):
        return
    sev = pd.read_csv(path)
    sev = sev[sev["size"] == 100]
    ms = [m for m in config.MODELS if m in set(sev.model)]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.1 * len(ms), 2.9), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        for cond in ["none", "char"]:
            d = sev[(sev.model == m) & (sev.condition == cond)]
            if d.empty:
                continue
            clean = d[d.perturbation == "clean"].spam_f1.iloc[0]
            for kind, ls in [("sub", "-"), ("space", "--")]:
                k = d[d.perturbation == kind].sort_values("rate")
                ax.plot([0] + list(k.rate), [clean] + list(k.spam_f1), ls=ls, lw=2, marker=MARKERS[cond],
                        ms=5, color=COLORS[cond],
                        label=f"{COND_NAMES[cond]}, {'substitution' if kind == 'sub' else 'spaces'}")
        ax.axvline(config.PERTURB_RATE, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_title(NAMES[m], fontsize=10)
        ax.set_xlabel("fraction of words perturbed", fontsize=8)
        ticks = [0] + config.SEVERITY_RATES
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.tick_params(labelsize=8)
        _style(ax)
    axes[0, 0].set_ylabel("Spam F1 (100% train data)", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, "severity")
