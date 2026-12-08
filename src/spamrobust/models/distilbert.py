"""DistilBERT fine-tuning (steps 2-3: Hansen's distilbert.py, unchanged except the
device, which now also uses Apple-silicon MPS when CUDA is absent).

Imports torch/transformers lazily so the classical pipeline runs without them.
"""
import random
import time

import numpy as np

from .. import config


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batches(tokenizer, texts, labels, batch_size, shuffle):
    import torch
    from torch.utils.data import DataLoader
    enc = tokenizer(list(texts), truncation=True, max_length=config.DISTILBERT_MAX_LEN,
                    padding=True, return_tensors="pt")
    items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
              "labels": torch.tensor(int(labels[i]))} for i in range(len(labels))]
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle)


def train_distilbert(texts, labels, lr=2e-5, epochs=3, batch_size=16, seed=config.SPLIT_SEED):
    """Fine-tune pretrained DistilBERT on the given texts only.

    Returns (model, tokenizer, seconds). Starts from the pretrained weights on every call.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed(seed)
    dev = device()
    tokenizer = AutoTokenizer.from_pretrained(config.DISTILBERT_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(config.DISTILBERT_NAME, num_labels=2)
    model.to(dev)
    labels = list(labels)
    loader = _batches(tokenizer, texts, labels, batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    start = time.time()
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    return model, tokenizer, time.time() - start


def predict(model, tokenizer, texts, batch_size=64):
    """0/1 predictions (1 = spam)."""
    import torch
    dev = device()
    model.eval()
    loader = _batches(tokenizer, texts, [0] * len(texts), batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items() if k != "labels"}
            preds.extend(model(**batch).logits.argmax(dim=-1).cpu().tolist())
    return preds
