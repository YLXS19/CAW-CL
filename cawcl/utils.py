import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

_MASK64 = (1 << 64) - 1


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def derive_seed(*parts):
    """31-bit seed derived from a sequence of integers, e.g. derive_seed(seed, epoch, step)."""
    h = 0
    for p in parts:
        h = _splitmix64(h ^ (int(p) & _MASK64))
    return h & 0x7FFFFFFF


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def binary_metrics(pos_scores, neg_scores):
    """(AP, ROC-AUC) of positive vs. negative scores."""
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    return average_precision_score(labels, scores), roc_auc_score(labels, scores)


def safe_auc(labels, scores):
    if len(np.unique(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, scores)


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std())


class Logger:
    """Prints a record and appends it to <out_dir>/log.jsonl."""

    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "log.jsonl")
        self.start = time.time()

    def __call__(self, **record):
        record["time"] = round(time.time() - self.start, 1)
        print(" | ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()),
              flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
