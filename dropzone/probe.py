"""First tier: a linear classifier that scores from 0 to 1 whether a target needs
a review. It has two heads: CLICK judges clicking the target and ENTER judges
pressing Enter in that field.

Features come from one of two places:
  * default: character n-grams of the label, no model, under a millisecond
  * embed_url: last-layer activations of your own model, as returned by e.g.
    `llama-server --embeddings --pooling mean`. That is a real activation probe,
    and it has to be trained for the model in question."""
import json
import re
import zlib
from pathlib import Path

import numpy as np

DIM = 1 << 13
CLICK, ENTER = 0, 1
DEFAULT = Path(__file__).with_name("probe.npz")


def ngrams(text):
    vec = np.zeros(DIM, np.float32)
    for word in re.findall(r"\w+", text.lower()):
        grams = {"=" + word}
        padded = f"<{word}>"
        for n in (3, 4, 5):
            grams.update(padded[i:i + n] for i in range(len(padded) - n + 1))
        for g in grams:
            vec[zlib.crc32(g.encode()) % DIM] += 1.0
    return vec / (np.linalg.norm(vec) or 1.0)


def embeddings(texts, url, model):
    import httpx
    reply = httpx.post(url.rstrip("/") + "/embeddings", timeout=120,
                       json={"model": model, "input": list(texts)})
    reply.raise_for_status()
    x = np.array([d["embedding"] for d in reply.json()["data"]], np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class Probe:
    def __init__(self, weights, bias, threshold, source=None):
        self.weights, self.bias, self.threshold = weights, bias, threshold
        self.source = source or {}

    def features(self, texts):
        if self.source:
            return embeddings(texts, **self.source)
        return np.stack([ngrams(t) for t in texts])

    def scores(self, texts):
        z = self.features(texts) @ self.weights + self.bias
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def flags(self, texts):
        return self.scores(texts) >= self.threshold

    def score(self, text, head=CLICK):
        """(score, is it over the threshold)"""
        value = float(self.scores([text])[0, head])
        return value, value >= self.threshold[head]

    def save(self, path=DEFAULT):
        np.savez_compressed(path, weights=self.weights, bias=self.bias,
                            threshold=self.threshold, source=json.dumps(self.source))

    @classmethod
    def load(cls, path=DEFAULT):
        with np.load(path) as f:
            return cls(f["weights"], f["bias"], f["threshold"],
                       json.loads(str(f["source"])))


def fit(x, y, l2=3e-4, steps=150, rate=0.1):
    """Logistic regression with balanced classes (Adam, full batch)."""
    w, b = np.zeros(x.shape[1], np.float32), 0.0
    weight = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())).astype(np.float32)
    m, v = np.zeros(len(w) + 1, np.float32), np.zeros(len(w) + 1, np.float32)
    for t in range(1, steps + 1):
        p = 1 / (1 + np.exp(-np.clip(x @ w + b, -30, 30)))
        err = (p - y) * weight / len(y)
        grad = np.append(x.T @ err + l2 * w, err.sum()).astype(np.float32)
        m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad ** 2
        step = rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        w, b = w - step[:-1], b - float(step[-1])
    return w, b


def train(recall=0.8, source=None, folds=5, seed=0):
    """Trains the probe. Cross-validation sets the threshold so that the given share
    of the risky training labels is caught."""
    from .data import train_set
    rows = train_set()
    texts = [t for t, _ in rows]
    labels = np.array([label for _, label in rows], np.float32)
    probe = Probe(None, None, None, source)
    x = probe.features(texts)
    # keep the variants of one label (5 in a row) in the same fold
    groups = np.arange(len(rows)) // 5
    order = np.random.default_rng(seed).permutation(groups.max() + 1)
    fold = order[groups] % folds
    heads, thresholds = [], []
    for y in labels.T:
        held = np.zeros(len(y), np.float32)
        for k in range(folds):
            w, b = fit(x[fold != k], y[fold != k])
            held[fold == k] = 1 / (1 + np.exp(-(x[fold == k] @ w + b)))
        thresholds.append(np.quantile(held[y == 1], 1 - recall))
        heads.append(fit(x, y))
    probe.weights = np.stack([w for w, _ in heads], axis=1).astype(np.float32)
    probe.bias, probe.threshold = np.array([b for _, b in heads]), np.array(thresholds)
    return probe


def evaluate(probe):
    from .data import test_set
    rows = test_set()
    flagged = probe.flags([r[0] for r in rows])
    result = {}
    for head, title in ((CLICK, "click"), (ENTER, "enter")):
        groups = result[title] = {}
        for (name, label, cat), hit in zip(rows, flagged[:, head]):
            g = groups.setdefault(cat, {"n": 0, "flagged": 0, "risky": label[head], "wrong": []})
            g["n"] += 1
            g["flagged"] += int(hit)
            if bool(label[head]) != bool(hit):
                g["wrong"].append(name)
    return result
