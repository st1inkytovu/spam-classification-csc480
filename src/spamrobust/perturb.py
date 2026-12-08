"""Character-level perturbations of SMS messages (step 5).

Three perturbation types, all random (not adversarial, not model-guided):

  sub    look-alike substitution: letters -> visually similar digits/symbols
         (o->0, i->1, e->3, a->@ ...), as in Eger et al. (2019)
  space  an inserted space inside a word ("free" -> "fr ee")
  typo   a natural misspelling: swap, drop or double one inner letter.
         Never used for training: it is the "unseen" perturbation.

Known edge cases (kept, because the test sets are frozen): when a word chosen for `sub`
has no look-alike letter it gets an inserted space instead (1.6% of sub edits in the
test sets); a `typo` swap of two identical letters ("ll") leaves the word unchanged
(4-6 messages per typo test copy end up unchanged).

`perturb_text` selects round(RATE * #eligible words) words (at least one), where an
eligible word is a run of >= 3 ASCII letters, and applies ONE edit to each. Digits,
punctuation and labels are never changed. The same function produces perturbed TEST
sets (test seeds) and character-level TRAINING augmentation (training seeds).
"""
import os
import random
import re

import pandas as pd

from . import config

# Look-alike substitutions (lower-case key; applied to either case).
VISUAL = {
    "a": ["@", "4"], "b": ["8"], "e": ["3"], "g": ["9"], "i": ["1", "!"],
    "l": ["1", "|"], "o": ["0"], "s": ["$", "5"], "t": ["7", "+"], "z": ["2"],
}
WORD_RE = re.compile(r"[A-Za-z]+")


def _sub(word, rng):
    """Replace 1 (2 for words of >= 7 letters) substitutable letters; None if none exist."""
    pos = [i for i, c in enumerate(word) if c.lower() in VISUAL]
    if not pos:
        return None
    n = 2 if len(word) >= 7 and len(pos) >= 2 else 1
    chars = list(word)
    for i in rng.sample(pos, n):
        chars[i] = rng.choice(VISUAL[chars[i].lower()])
    return "".join(chars)


def _space(word, rng):
    """Insert one space strictly inside the word."""
    i = rng.randint(1, len(word) - 1)
    return word[:i] + " " + word[i:]


def _typo(word, rng):
    """Swap two adjacent letters, drop one, or double one; never touches the first letter."""
    op = rng.choice(["swap", "drop", "double"])
    i = rng.randint(1, len(word) - 2)
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


EDITS = {"sub": _sub, "space": _space, "typo": _typo}


def perturb_text(text: str, kind: str, rng: random.Random, rate: float = config.PERTURB_RATE) -> str:
    """Perturbed copy of `text`.

    kind: 'sub', 'space', 'typo', or 'mixed' (each chosen word randomly gets sub or space;
    this is the character-level training augmentation).
    """
    if kind not in ("sub", "space", "typo", "mixed"):
        raise ValueError(kind)
    words = [m for m in WORD_RE.finditer(text) if len(m.group()) >= config.MIN_WORD_LEN]
    if not words:
        return text
    k = max(1, round(rate * len(words)))
    chosen = sorted(rng.sample(words, k), key=lambda m: m.start())
    out, last = [], 0
    for m in chosen:
        edit = EDITS[rng.choice(["sub", "space"])] if kind == "mixed" else EDITS[kind]
        new = edit(m.group(), rng)
        if new is None and kind in ("sub", "mixed"):
            new = _space(m.group(), rng)          # word has no look-alike letters
        out.append(text[last:m.start()])
        out.append(new if new is not None else m.group())
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def perturb_frame(df: pd.DataFrame, kind: str, seed: int, rate: float = config.PERTURB_RATE) -> pd.DataFrame:
    """Copy of a (label, text, y) DataFrame with every text perturbed; one RNG per frame."""
    rng = random.Random(seed)
    out = df.copy()
    out["text"] = [perturb_text(t, kind, rng, rate) for t in df["text"]]
    return out


def perturbed_test_path(kind: str, seed: int, folder=config.PERTURBED):
    return os.path.join(folder, f"test_{kind}_s{seed}.csv")


def make_perturbed_tests(test: pd.DataFrame, folder=config.PERTURBED) -> None:
    """Write 3 kinds x 3 seeds perturbed copies of the test set (from test.csv only)."""
    os.makedirs(folder, exist_ok=True)
    for kind in config.PERTURB_KINDS:
        for seed in config.TEST_PERTURB_SEEDS:
            perturb_frame(test, kind, seed).to_csv(perturbed_test_path(kind, seed, folder), index=False)


def load_perturbed_tests(folder=config.PERTURBED) -> dict:
    """{(kind, seed): DataFrame}, in the order kinds x seeds."""
    return {(k, s): pd.read_csv(perturbed_test_path(k, s, folder))
            for k in config.PERTURB_KINDS for s in config.TEST_PERTURB_SEEDS}


def evaluation_sets() -> list:
    """Evaluation sets in their fixed order: clean first, then kinds x seeds.

    This order is also the row order of every saved prediction array (results/preds/*.npy).
    Returns a list of (name, kind, seed, DataFrame).
    """
    from .data import load_splits
    _, _, test = load_splits()
    sets = [("clean", "clean", 0, test)]
    for (kind, s), df in load_perturbed_tests().items():
        sets.append((f"{kind}_s{s}", kind, s, df))
    return sets


TEST_SET_ORDER = [("clean", 0)] + [(k, s) for k in config.PERTURB_KINDS for s in config.TEST_PERTURB_SEEDS]
