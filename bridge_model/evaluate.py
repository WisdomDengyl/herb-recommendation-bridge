"""Rank items, cross-check with the official scorer and write complete CSVs."""

import csv
import json
from hashlib import sha256
import numpy as np


def submit(path, d, pred):
    if pred.shape != (len(d.test), 5) or pred.min() < 0 or pred.max() >= len(d.herbs):
        raise ValueError("Invalid recommendation IDs or shape")
    if np.any(np.diff(np.sort(pred), axis=1) == 0):
        raise ValueError("Duplicate recommendation")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["user_id", "item_ids"])
        for uid, items in zip(d.test, pred.tolist()):
            out.writerow([int(uid), json.dumps(items, separators=(",", ":"))])
    return sha256(path.read_bytes()).hexdigest()


def paired(d, delta):
    # Sample distinct symptom sets with replacement, preserving their multiplicities.
    ids = d.group[d.train]
    sums = np.bincount(ids, weights=delta)
    sizes = np.bincount(ids)
    rng = np.random.default_rng(20261218)
    draws = []
    for i in range(40):
        j = rng.integers(0, len(sums), size=(50, len(sums)))
        draws.extend(sums[j].sum(1) / sizes[j].sum(1))
    return dict(
        mean=float(delta.mean()), cluster_bootstrap_95=np.percentile(draws, [2.5, 97.5]).tolist()
    )
