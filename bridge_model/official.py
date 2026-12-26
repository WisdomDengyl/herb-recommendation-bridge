"""Official inputs and common evaluation code for the Bridge model."""

import csv
import os
from pathlib import Path
import json
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BRIDGE_DATA_DIR", HERE.parent)).resolve()
OUT = Path(os.environ.get("BRIDGE_OUTPUT_DIR", HERE.parent / "outputs" / "bridge")).resolve()
SEMANTIC_DIR = Path(os.environ.get("BRIDGE_SEMANTIC_DIR", HERE.parent / "local" / "semantic")).resolve()
WORK = OUT / "work"
N_BLOCKS = 4
FILES = (
    "data/user_features.csv",
    "data/items.csv",
    "data/symptoms.csv",
    "data/test.csv",
    "data/train_interactions.csv",
    "features/symptom_bge.npz",
    "features/herb_bge.npz",
)


def verify():
    sums = {
        name: digest
        for digest, name in (
            row.split()
            for row in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
            if row.strip()
        )
    }
    for name in FILES + ("metrics.py", "data.py"):
        if sha256((ROOT / name).read_bytes()).hexdigest() != sums[name]:
            raise ValueError("Input mismatch " + name)
    return {k: sums[k] for k in FILES}


def rows(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))[1:]


class Inputs:
    def __init__(self):
        self.hashes = verify()
        self.herbs = [name for i, name in sorted(rows("items"), key=lambda r: int(r[0]))]
        self.sym = [name for i, name in sorted(rows("symptoms"), key=lambda r: int(r[0]))]
        feats = {int(i): tuple(sorted(json.loads(ss))) for i, ss in rows("user_features")}
        self.test = np.array([int(row[0]) for row in rows("test")])
        self.train = np.setdiff1d(list(feats), self.test)
        assert np.array_equal(np.r_[self.train, self.test], np.arange(len(feats)))
        self.keys = [feats[i] for i in range(len(feats))]
        self.x = np.zeros((len(feats), len(self.sym)), "f")
        self.y = np.zeros((len(self.train), len(self.herbs)), "f")
        for i, a in enumerate(self.keys):
            self.x[i, list(a)] = 1
        for i, j in rows("train_interactions"):
            self.y[int(i), int(j)] = 1
        assert np.all(self.y.sum(1) > 0)
        self.semb, self.hemb = [
            self.emb(key, names) for key, names in [("symptom", self.sym), ("herb", self.herbs)]
        ]
        unique = {key: i for i, key in enumerate(dict.fromkeys(self.keys))}
        self.group = np.array([unique[a] for a in self.keys])

    def emb(self, key, names):
        with np.load(ROOT / "features" / (key + "_bge.npz"), allow_pickle=False) as z:
            assert z[key + "_names"].tolist() == names
            return z["vectors"].astype("f")

    def splits(self, test_only=False):
        for i, val in enumerate(np.array_split(self.train, N_BLOCKS) + [self.test]):
            if test_only and i < N_BLOCKS:
                continue
            fit = np.setdiff1d(self.train, val)
            yield str(i) if i < N_BLOCKS else "test", fit, val

    def group_rows(self, q):
        _, idx, rev = np.unique(self.group[q], return_index=True, return_inverse=True)
        return q[idx], rev.ravel()


def burst_labels(y, fit):
    """Local frequency after excluding the current row and all held-out records."""
    r, c = np.nonzero(y)
    pos = fit[r]
    f = y.mean(0)[c]
    stride = 2 * int(fit.max()) + 2
    keys = c * stride + pos
    db = np.sort(keys)
    ptr = np.r_[0, np.cumsum(np.bincount(r))][:-1]
    bias = np.zeros(len(r), "f")
    for radius in (12, 36, 85):
        n = (
            np.searchsorted(fit, pos + radius, side="right")
            - np.searchsorted(fit, pos - radius)
            - 1
        )
        count = (
            np.searchsorted(db, keys + radius, side="right")
            - np.searchsorted(db, keys - radius)
            - 1
        )
        uplift = (count / np.maximum(n, 1) - f) / (1 - f).clip(0.05)
        z = uplift * np.sqrt(n / f.clip(0.03))
        strength = (
            1
            / (1 + np.exp(-np.clip((uplift - 0.21) * 14, -40, 40)))
            / (1 + np.exp(-np.clip(z - 4.5, -40, 40)))
        )
        peak = np.maximum.reduceat(z, ptr)[r]
        share = np.clip(z / np.maximum(peak, 0.1), 0, 1)
        bias = np.maximum(bias, strength * share**1.65)
    m = np.zeros_like(y)
    m[r, c] = bias
    return m


def top(score):
    if not np.isfinite(score).all():
        raise ValueError("Invalid score")
    return np.argsort(-score, kind="stable")[:, :5]


def values(truth, ids):
    return 2 * np.take_along_axis(truth, ids, 1).sum(1).astype(float) / (5 + truth.sum(1))


def save_scores(path, idx, models):
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez(path, idx=idx, **{key: v.astype("f") for key, v in models.items()})
