"""Uniform interface over all four models.

    predict_fn, seconds = fit(model_name, texts, labels, seed=0, **params)
    y_hat = predict_fn(list_of_texts)          # numpy array of 0/1

`params` default to config.BEST_PARAMS[model_name]. `seconds` is training time only.
"""
import time

import numpy as np

from .. import config
from .linear import BUILDERS


def fit(model_name, texts, labels, seed=0, **params):
    params = params or dict(config.BEST_PARAMS[model_name])
    if model_name == "distilbert":
        from .distilbert import predict, train_distilbert
        model, tok, secs = train_distilbert(texts, labels, params["lr"], params["epochs"],
                                            params["batch_size"], seed=seed)
        return (lambda xs: np.asarray(predict(model, tok, list(xs)))), secs
    if model_name not in BUILDERS:
        raise ValueError(f"unknown model {model_name!r}; choose from {config.MODELS}")
    pipe = BUILDERS[model_name](**params)
    start = time.time()
    pipe.fit(texts, labels)
    secs = time.time() - start
    return (lambda xs: pipe.predict(xs)), secs
