"""Training-set construction for every experimental condition (step 6).

Every condition starts from a fixed real training subset and ADDS synthetic
examples; real messages are never altered or removed. For a given
(size, condition, seed) every model receives the identical DataFrame.

  none        real messages only
  dup         CONTROL: + an exact copy of every message (same size / optimisation
              steps as char and eda, no new information)
  char        + one perturbed copy of every message (each chosen word: sub OR space)
  char_sub    + one copy with look-alike substitutions only     (cross-perturbation)
  char_space  + one copy with inserted spaces only              (cross-perturbation)
  char_spam   ABLATION of char: + one copy of every message in which only the SPAM
              copies are perturbed (mixed edits) and ham copies are exact duplicates
  eda         + one EDA copy of every message (SR / RI / RD, alpha 0.1)
  llm         + LLM-generated messages from data/llm/llm_pool.csv: as many as the
              real subset where the pool allows, at the real subset's spam rate
"""
import random

import pandas as pd

from .. import config
from ..data import load_train_subset
from ..perturb import perturb_frame
from .eda import eda_text

CHAR_KIND = {"char": "mixed", "char_sub": "sub", "char_space": "space"}


def _llm_sample(real: pd.DataFrame, aug_seed: int, pool_path=config.LLM_POOL) -> pd.DataFrame:
    """Draw up to len(real) pool messages at the real spam rate.

    If either class of the pool is too small, the total is reduced so that the spam
    rate is still kept (both classes shrink together).
    """
    pool = pd.read_csv(pool_path)
    spam, ham = pool[pool["y"] == 1], pool[pool["y"] == 0]
    rate = real["y"].mean()
    caps = [len(real)]
    if rate > 0:
        caps.append(len(spam) / rate)
    if rate < 1:
        caps.append(len(ham) / (1 - rate))
    n_total = int(min(caps))
    n_spam = min(len(spam), round(n_total * rate))
    n_ham = min(len(ham), n_total - n_spam)
    return pd.concat([spam.sample(n_spam, random_state=aug_seed),
                      ham.sample(n_ham, random_state=aug_seed)])[["label", "text", "y"]]


def build_training_set(size: int, condition: str, seed: int) -> pd.DataFrame:
    """DataFrame (label, text, y, synthetic) for one (size %, condition, seed)."""
    real = load_train_subset(size)[["label", "text", "y"]].copy()
    real["synthetic"] = 0
    aug_seed = config.augmentation_seed(size, seed)

    if condition == "none":
        return real
    if condition == "dup":
        extra = real.copy()
    elif condition == "char_spam":
        extra = real.copy()
        is_spam = extra["y"] == 1
        extra.loc[is_spam, "text"] = perturb_frame(real[is_spam], "mixed", aug_seed)["text"].values
    elif condition in CHAR_KIND:
        extra = perturb_frame(real, CHAR_KIND[condition], aug_seed)
    elif condition == "eda":
        rng = random.Random(aug_seed)
        extra = real.copy()
        extra["text"] = [eda_text(t, rng) for t in real["text"]]
    elif condition == "llm":
        extra = _llm_sample(real, aug_seed)
    else:
        raise ValueError(f"unknown condition {condition!r}")
    extra = extra.copy()
    extra["synthetic"] = 1
    out = pd.concat([real, extra], ignore_index=True)
    return out.sample(frac=1, random_state=aug_seed).reset_index(drop=True)
