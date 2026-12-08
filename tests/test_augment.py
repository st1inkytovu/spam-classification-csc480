import pandas as pd
import pytest

from spamrobust import config
from spamrobust.augment import build_training_set
from spamrobust.data import load_train_subset


def key(df):
    return sorted(zip(df.text, df.y))


@pytest.mark.parametrize("cond", config.ALL_CONDITIONS)
@pytest.mark.parametrize("size", [10, 30])
def test_real_messages_kept_exactly(size, cond):
    real = load_train_subset(size)
    df = build_training_set(size, cond, 0)
    assert key(df[df.synthetic == 0]) == key(real)


@pytest.mark.parametrize("cond", ["dup", "char", "char_sub", "char_space", "eda", "llm"])
def test_synthetic_size_and_spam_rate(cond):
    real = load_train_subset(30)
    df = build_training_set(30, cond, 1)
    syn = df[df.synthetic == 1]
    assert len(syn) == len(real)
    assert abs(syn.y.mean() - real.y.mean()) < 0.002


@pytest.mark.parametrize("cond", ["dup", "char", "char_sub", "char_space", "eda"])
def test_copies_keep_labels(cond):
    """char/eda/dup produce exactly one labelled copy per real message, so the label multiset is unchanged."""
    df = build_training_set(10, cond, 0)
    assert df[df.synthetic == 1].y.value_counts().to_dict() == df[df.synthetic == 0].y.value_counts().to_dict()


def test_dup_is_exact_copy():
    df = build_training_set(10, "dup", 0)
    assert key(df[df.synthetic == 1]) == key(df[df.synthetic == 0])


def test_llm_capped_by_pool_at_full_size():
    pool = pd.read_csv(config.LLM_POOL)
    df = build_training_set(100, "llm", 0)
    syn = df[df.synthetic == 1]
    assert len(syn) <= len(pool)
    assert set(syn.text) <= set(pool.text)
    assert abs(syn.y.mean() - df[df.synthetic == 0].y.mean()) < 0.002


def test_deterministic_and_seed_sensitive():
    a, b, c = (build_training_set(10, "char", s) for s in (0, 0, 1))
    assert a.equals(b) and not a.equals(c)


def test_none_has_no_synthetic():
    assert build_training_set(10, "none", 2).synthetic.sum() == 0


def test_unknown_condition():
    with pytest.raises(ValueError):
        build_training_set(10, "bogus", 0)


def test_augmentation_seeds_disjoint_from_test_seeds():
    seeds = {config.augmentation_seed(s, k) for s in config.TRAIN_SIZES for k in config.TRAIN_SEEDS}
    assert not seeds & set(config.TEST_PERTURB_SEEDS) and config.SEVERITY_SEED not in seeds


def test_llm_sampler_keeps_spam_rate_when_spam_is_scarce(tmp_path, monkeypatch):
    """Review finding M1: a pool short of spam must shrink BOTH classes, not dilute the spam rate."""
    from spamrobust.augment import _llm_sample
    pool = pd.DataFrame({"label": ["spam"] * 20 + ["ham"] * 2000,
                         "text": [f"s{i}" for i in range(20)] + [f"h{i}" for i in range(2000)],
                         "y": [1] * 20 + [0] * 2000})
    path = tmp_path / "pool.csv"
    pool.to_csv(path, index=False)
    real = pd.DataFrame({"label": "x", "text": "x", "y": [1] * 130 + [0] * 870})
    out = _llm_sample(real, 0, path)
    assert out.y.sum() == 20 and abs(out.y.mean() - 0.13) < 0.005


def test_llm_sampler_all_spam_no_division_error(tmp_path):
    from spamrobust.augment import _llm_sample
    pool = pd.DataFrame({"label": ["spam", "ham"], "text": ["a", "b"], "y": [1, 0]})
    path = tmp_path / "pool.csv"
    pool.to_csv(path, index=False)
    out = _llm_sample(pd.DataFrame({"label": "x", "text": "x", "y": [1, 1]}), 0, path)
    assert list(out.y) == [1]
