"""The loader reads every raw message, and the released splits contain only raw messages."""
import pandas as pd

from spamrobust import config
from spamrobust.data import load_raw, load_splits, repair_splits


def test_loader_reads_every_line():
    n_lines = sum(1 for _ in open(config.RAW_FILE, encoding="utf-8"))
    raw = load_raw()
    assert len(raw) == n_lines == 5574
    assert raw["text"].str.contains('"').any()          # quotes are kept, not parsed


def test_splits_hold_only_raw_messages():
    raw = set(load_raw()["text"])
    splits = pd.concat(load_splits())
    assert splits["text"].isin(raw).all()
    assert splits["text"].nunique() == len(raw)       # every unique message is in exactly one split


def test_repair_is_idempotent():
    assert sum(repair_splits().values()) == 0          # nothing left to repair; no file is rewritten
