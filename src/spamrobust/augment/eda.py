"""Word-level EDA augmentation (Wei & Zou, 2019): synonym replacement (SR),
random insertion (RI) and random deletion (RD). Each augmented copy uses one
randomly chosen operation with alpha = config.EDA_ALPHA. Synonyms come from WordNet
(`python -m nltk.downloader wordnet omw-1.4`).
"""
import random

from .. import config

# Small stop-word list (as in the reference EDA code): never replaced by synonyms.
STOP = set("""i me my myself we our ours ourselves you your yours yourself yourselves he him
his himself she her hers herself it its itself they them their theirs themselves what which
who whom this that these those am is are was were be been being have has had having do does
did doing a an the and but if or because as until while of at by for with about against
between into through during before after above below to from up down in out on off over
under again further then once here there when where why how all any both each few more most
other some such no nor not only own same so than too very s t can will just don should now
u ur ok lor""".split())

_wordnet = None


def synonyms(word: str) -> list:
    """WordNet synonyms of `word` (alphabetic, lower-case, excluding the word itself), in WordNet order."""
    global _wordnet
    if _wordnet is None:
        from nltk.corpus import wordnet
        _wordnet = wordnet
    syns = []
    for syn in _wordnet.synsets(word):
        for lemma in syn.lemmas():
            w = lemma.name().replace("_", " ").replace("-", " ").lower()
            if w != word and w.replace(" ", "").isalpha() and w not in syns:
                syns.append(w)
    return syns


def synonym_replacement(words, n, rng):
    """Replace up to n non-stop alphabetic words with a random synonym."""
    out = words[:]
    cands = [i for i, w in enumerate(words) if w.lower() not in STOP and w.isalpha()]
    rng.shuffle(cands)
    done = 0
    for i in cands:
        syns = synonyms(words[i].lower())
        if syns:
            out[i] = rng.choice(syns)
            done += 1
        if done >= n:
            break
    return out


def random_insertion(words, n, rng):
    """n times: insert a synonym of a random word at a random position (10 tries each)."""
    out = words[:]
    for _ in range(n):
        for _try in range(10):
            w = rng.choice(words)
            syns = synonyms(w.lower()) if w.isalpha() else []
            if syns:
                out.insert(rng.randint(0, len(out)), rng.choice(syns))
                break
    return out


def random_deletion(words, p, rng):
    """Drop each word with probability p; always keep at least one word."""
    if len(words) == 1:
        return words
    out = [w for w in words if rng.random() > p]
    return out or [rng.choice(words)]


def eda_text(text: str, rng: random.Random, alpha: float = config.EDA_ALPHA) -> str:
    """One EDA augmentation of `text` (operation chosen uniformly from SR, RI, RD)."""
    words = text.split()
    if not words:
        return text
    n = max(1, int(alpha * len(words)))
    op = rng.choice(["sr", "ri", "rd"])
    if op == "sr":
        new = synonym_replacement(words, n, rng)
    elif op == "ri":
        new = random_insertion(words, n, rng)
    else:
        new = random_deletion(words, alpha, rng)
    return " ".join(new)
