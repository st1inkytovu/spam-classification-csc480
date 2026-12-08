"""Clean raw LLM generations into the pool used by the `llm` condition.

Filters, in order:
  1. invalid JSON lines / empty text / unknown label
  2. exact duplicates within the pool (case- and whitespace-insensitive)
  3. near-duplicates of ANY real message (train, val or test): character 3-gram
     TF-IDF cosine >= threshold. Guards against the LLM reproducing memorised
     messages of the public dataset, which would leak test data into training.
  4. near-duplicates within the pool (greedy, first occurrence kept)
"""
import glob
import json
import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .. import config
from ..data import load_splits


def read_raw(raw_dir=config.LLM_RAW):
    rows, bad = [], 0
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                t, lab = str(o["text"]).strip(), o["label"]
                if not t or lab not in ("spam", "ham"):
                    raise ValueError
                rows.append({"label": lab, "text": t, "source": os.path.basename(path)})
            except (ValueError, KeyError, TypeError):
                bad += 1
    return pd.DataFrame(rows), bad


def build_pool(raw_dir=config.LLM_RAW, out=config.LLM_POOL, threshold=config.LLM_DEDUP_THRESHOLD) -> dict:
    """Write the cleaned pool (and the removed near-duplicates) and return filter counts."""
    pool, bad = read_raw(raw_dir)
    report = {"raw": len(pool), "invalid": bad}

    pool["norm"] = pool.text.str.lower().str.replace(r"\s+", " ", regex=True)
    before = len(pool)
    pool = pool.drop_duplicates("norm")
    report["exact_duplicates"] = before - len(pool)

    train, val, test = load_splits()
    real = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True)
    vec.fit(pd.concat([real.text, pool.text]))
    sim = cosine_similarity(vec.transform(pool.text), vec.transform(real.text))
    pool["max_sim_real"] = sim.max(axis=1)
    pool["nearest_split"] = real.split.values[sim.argmax(axis=1)]
    drop = pool.max_sim_real >= threshold
    report["near_duplicates_of_real"] = int(drop.sum())
    report["near_duplicates_of_real_by_split"] = pool[drop].nearest_split.value_counts().to_dict()
    pool[drop][["label", "text", "max_sim_real", "nearest_split"]].to_csv(
        os.path.join(os.path.dirname(out), "removed_near_duplicates.csv"), index=False)

    pool = pool[~drop].reset_index(drop=True)
    s = cosine_similarity(vec.transform(pool.text))
    keep = []
    for i in range(len(pool)):
        if not any(s[i, j] >= threshold for j in keep):
            keep.append(i)
    report["near_duplicates_within_pool"] = len(pool) - len(keep)
    pool = pool.iloc[keep].copy()
    pool["y"] = (pool.label == "spam").astype(int)
    pool[["label", "text", "y", "source", "max_sim_real"]].to_csv(out, index=False)
    report.update(final=len(pool), spam=int(pool.y.sum()), ham=int((pool.y == 0).sum()),
                  median_max_sim=float(pool.max_sim_real.median()))
    return report
