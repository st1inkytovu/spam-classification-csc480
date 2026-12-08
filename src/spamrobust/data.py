"""Loading the SMS Spam Collection and the fixed splits (step 1).

The splits in data/splits/ were created once by `make_splits` and are checked
against data/MANIFEST.sha256; every experiment reads them, none re-splits.

Quote fix (v2): the original loader used pandas' default CSV quoting, so a message
starting with `"` was parsed up to the next quote. That stripped the quotes from 52 ham
messages and merged 3 ham messages into one training text (5,572 instead of 5,574
messages). `load_raw` now reads the file with quoting disabled, and `repair_splits`
corrected the existing splits IN PLACE (same message-to-split assignment; the merged
training row was replaced by its 3 messages) instead of re-splitting.
"""
import csv
import io
import os
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    """Raw corpus as a DataFrame (label, text, y) with y = 1 for spam."""
    if not os.path.exists(path):
        blob = urllib.request.urlopen(config.RAW_URL).read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            with z.open("SMSSpamCollection") as src, open(path, "wb") as dst:
                dst.write(src.read())
    df = pd.read_csv(path, sep="\t", names=["label", "text"], encoding="utf-8",
                     quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def make_splits(out=config.SPLITS, force=False) -> dict:
    """Deduplicate, then stratified 70/10/20 split plus nested 10/30/100% training subsets.

    Identical logic to the original splits.py (Hansen); refuses to overwrite unless force=True.
    NOTE: the released splits were made with the old (quote-stripping) loader and then
    repaired by `repair_splits`; re-running this function gives a DIFFERENT split.
    """
    if os.path.exists(os.path.join(out, "train.csv")) and not force:
        raise FileExistsError(f"{out} already holds splits; they are fixed. Use force=True to rebuild.")
    df = load_raw()
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    train, temp = train_test_split(df, test_size=config.VAL_FRAC + config.TEST_FRAC,
                                   stratify=df["y"], random_state=config.SPLIT_SEED)
    val, test = train_test_split(temp, test_size=config.TEST_FRAC / (config.VAL_FRAC + config.TEST_FRAC),
                                 stratify=temp["y"], random_state=config.SPLIT_SEED)
    os.makedirs(out, exist_ok=True)
    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        part.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    for frac in config.TRAIN_SIZES:
        if frac < 100:
            sub, _ = train_test_split(train, train_size=frac / 100, stratify=train["y"],
                                      random_state=config.SPLIT_SEED)
        else:
            sub = train
        sub.to_csv(os.path.join(out, f"train_{frac}pct.csv"), index=False)
    return parts


def _merged_parts(text, raw):
    """Consecutive raw messages whose lines, joined as the old parser joined them, give `text`."""
    strip = lambda s: s.replace('"', "")
    target = strip(text)
    for i in range(len(raw)):
        joined = raw["text"].iat[i]
        if not target.startswith(strip(joined)):
            continue
        for j in range(i + 1, min(i + 10, len(raw))):
            joined += "\n" + raw["label"].iat[j] + "\t" + raw["text"].iat[j]
            if strip(joined) == target:
                return list(raw["text"].iloc[i:j + 1])
    return None


def repair_splits(folder=config.SPLITS) -> dict:
    """Replace quote-damaged texts in every split file with the raw messages (in place).

    A split text that is not a raw message is matched to the unique raw message that equals
    it once quote characters are removed. The one text that swallowed several lines is
    replaced by the raw messages it contains, in their raw order. Raises if any text cannot
    be matched unambiguously. Returns {file: number of rows changed}.
    """
    all_raw = load_raw()
    raw = all_raw.drop_duplicates(subset="text", keep="first")
    raw_texts = list(raw["text"])
    known = set(raw_texts)
    by_key = {}
    for t in raw_texts:
        by_key.setdefault(t.replace('"', ""), []).append(t)
    label_of = dict(zip(raw["text"], raw["label"]))
    changed = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(folder, name), dtype={"text": str}, keep_default_na=False)
        rows, n = [], 0
        for r in df.itertuples(index=False):
            if r.text in known:
                rows.append((r.label, r.text))
                continue
            n += 1
            match = by_key.get(r.text.replace('"', ""), [])
            if len(match) == 1:
                rows.append((label_of[match[0]], match[0]))
                continue
            parts = _merged_parts(r.text, all_raw)
            if parts is None:
                raise ValueError(f"{name}: cannot match {r.text[:80]!r}")
            if any(label_of[p] != r.label for p in parts):
                raise ValueError(f"{name}: merged row spans different labels")
            rows += [(r.label, p) for p in parts]
        if n:
            out = pd.DataFrame(rows, columns=["label", "text"])
            out["y"] = (out["label"] == "spam").astype(int)
            out.to_csv(os.path.join(folder, name), index=False)
        changed[name] = n
    return changed


def load_splits(folder=config.SPLITS):
    """(train, val, test) DataFrames with columns label, text, y."""
    return tuple(pd.read_csv(os.path.join(folder, f"{s}.csv")) for s in ("train", "val", "test"))


def load_train_subset(size: int, folder=config.SPLITS) -> pd.DataFrame:
    """The fixed stratified training subset with `size` % of the training split."""
    if size not in config.TRAIN_SIZES:
        raise ValueError(f"size must be one of {config.TRAIN_SIZES}")
    return pd.read_csv(os.path.join(folder, f"train_{size}pct.csv"))
