"""Data-integrity checks that every audit should start with.

  manifest    sha256 of every file under data/ (raw corpus, splits, LLM data); `verify`
              fails if anything changed since the manifest was written.
  leakage     no EXACT text shared between train/val/test; subsets nested in train;
              LLM pool has no near-copy of a validation or test message (recomputed).
              Note: near-duplicate (reformatted) messages DO occur across train/test; they are
              quantified in the analysis (stats.near_duplicates), not treated as a failure.
"""
import hashlib
import os

import pandas as pd

from . import config
from .data import load_splits, load_train_subset

TRACKED = ["raw", "splits", "perturbed", "llm"]


def _files():
    for sub in TRACKED:
        for dirpath, _, names in os.walk(config.DATA / sub):
            for n in sorted(names):
                if not n.startswith("."):
                    yield os.path.join(dirpath, n)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest():
    lines = [f"{sha256(p)}  {os.path.relpath(p, config.DATA)}" for p in sorted(_files())]
    config.MANIFEST.write_text("\n".join(lines) + "\n")
    return len(lines)


def verify_manifest():
    """List of problems (empty when every tracked file matches the manifest)."""
    want = dict(reversed(line.split("  ", 1)) for line in config.MANIFEST.read_text().splitlines() if line)
    problems = [f"untracked: {os.path.relpath(p, config.DATA)}" for p in _files()
                if os.path.relpath(p, config.DATA) not in want]
    for rel, digest in want.items():
        p = config.DATA / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256(p) != digest:
            problems.append(f"changed: {rel}")
    return problems


def check_leakage():
    """List of problems (empty when the splits and LLM pool are clean)."""
    train, val, test = load_splits()
    problems = []
    for a, b, A, B in [("train", "val", train, val), ("train", "test", train, test), ("val", "test", val, test)]:
        n = len(set(A.text) & set(B.text))
        if n:
            problems.append(f"{n} texts shared by {a} and {b}")
    for size in config.TRAIN_SIZES:
        if not set(load_train_subset(size).text) <= set(train.text):
            problems.append(f"train_{size}pct is not a subset of train")
    if not set(load_train_subset(10).text) <= set(load_train_subset(30).text):
        problems.append("10% subset not nested in 30% subset (LLM seeds come from the 10% subset)")
    if config.LLM_POOL.exists():
        pool = pd.read_csv(config.LLM_POOL)
        # recompute similarity independently of the pool's stored column
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        held_out = pd.concat([val.text, test.text])
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True)
        vec.fit(pd.concat([train.text, held_out, pool.text]))
        sim = cosine_similarity(vec.transform(pool.text), vec.transform(held_out)).max()
        if sim >= config.LLM_DEDUP_THRESHOLD:
            problems.append(f"LLM pool has a near-duplicate of a val/test message (cosine {sim:.3f})")
        if set(pool.text) & (set(val.text) | set(test.text)):
            problems.append("LLM pool contains a validation/test message verbatim")
    return problems
