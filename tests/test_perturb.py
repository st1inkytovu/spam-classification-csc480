import random
import re

import pandas as pd
import pytest

from spamrobust import config
from spamrobust.perturb import VISUAL, WORD_RE, perturb_frame, perturb_text

MSG = "URGENT! Your mobile number 07808726822 has won a cash prize. Call now to claim your reward"


def eligible(text):
    return [w for w in WORD_RE.findall(text) if len(w) >= config.MIN_WORD_LEN]


@pytest.mark.parametrize("kind", ["sub", "space", "typo", "mixed"])
def test_deterministic_given_seed(kind):
    assert perturb_text(MSG, kind, random.Random(5)) == perturb_text(MSG, kind, random.Random(5))


@pytest.mark.parametrize("kind", ["sub", "space", "typo", "mixed"])
def test_digits_and_punctuation_preserved(kind):
    for s in range(50):
        out = perturb_text(MSG, kind, random.Random(s))
        assert "07808726822" in out.replace(" ", "")
        assert out.count("!") >= MSG.count("!")


def test_space_only_inserts_spaces():
    for s in range(50):
        out = perturb_text(MSG, "space", random.Random(s))
        assert out.replace(" ", "") == MSG.replace(" ", "")
        n_words = len(eligible(MSG))
        assert out.count(" ") - MSG.count(" ") == max(1, round(config.PERTURB_RATE * n_words))


def test_sub_only_uses_lookalikes_or_spaces():
    allowed = {c for v in VISUAL.values() for c in v} | {" "}
    for s in range(50):
        out = perturb_text(MSG, "sub", random.Random(s))
        if len(out) == len(MSG):
            for a, b in zip(MSG, out):
                if a != b:
                    assert b in VISUAL[a.lower()]
        else:  # fallback: a chosen word without look-alike letters got a space instead
            assert set(out) - set(MSG) <= allowed


def test_no_eligible_words_unchanged():
    assert perturb_text("ok 2 u :)", "sub", random.Random(0)) == "ok 2 u :)"


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        perturb_text(MSG, "nope", random.Random(0))


def test_frame_labels_untouched():
    df = pd.DataFrame({"label": ["spam", "ham"], "text": [MSG, "See you at the library later"], "y": [1, 0]})
    out = perturb_frame(df, "mixed", 3)
    assert list(out.y) == [1, 0] and list(out.label) == ["spam", "ham"]
    assert (out.text != df.text).all()
