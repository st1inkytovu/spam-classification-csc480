"""Classical TF-IDF models (steps 2-3: Hansen's logreg.py / svm.py; LR-char added in step 8).

Change from the original svm.py: LinearSVC now gets a fixed random_state. The original
left it unseeded; liblinear's dual solver shuffles with NumPy's global RNG, which made
1 of 1,954,260 saved classical predictions differ between two identical runs.

Each builder returns an unfitted sklearn Pipeline. The vectoriser lives inside the
pipeline, so its vocabulary is fit only on the texts passed to `fit`.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .. import config


def logreg_pipeline(C=1.0) -> Pipeline:
    """Word unigram+bigram TF-IDF + logistic regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def svm_pipeline(C=1.0) -> Pipeline:
    """Word unigram+bigram TF-IDF + linear SVM."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LinearSVC(C=C, max_iter=10000, random_state=config.SPLIT_SEED)),
    ])


def charlr_pipeline(C=1.0) -> Pipeline:
    """Character 2-5-gram TF-IDF (within word boundaries) + logistic regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(C=C, max_iter=2000)),
    ])


BUILDERS = {"logreg": logreg_pipeline, "svm": svm_pipeline, "charlr": charlr_pipeline}
