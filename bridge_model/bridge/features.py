"""Vocabulary-only language priors, estimated independently of label data."""

import sys
from pathlib import Path
import json
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from official import Inputs, ROOT, SEMANTIC_DIR, top, values
from semantic import topics, boost
from domain_gate import prob
from mix import load


def lexicon(d):
    raw = (SEMANTIC_DIR / "vocabulary.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "3dca77fbb06fcf06cfb0baf85b2c6132c37d019f39c1183d0e7c0b47eff4fa25"
    ):
        raise ValueError("Vocabulary hash mismatch")
    rows = json.loads(raw)["rows"]
    if set(rows) != set(d.sym):
        raise ValueError("Missing keyword")
    scores = np.zeros((3, len(d.sym), len(d.herbs)), dtype="f")
    reg = np.zeros(len(d.sym), "f")
    ids = {s: i for i, s in enumerate(d.herbs)}
    for i, s in enumerate(d.sym):
        a, b, reg[i], c = rows[s]
        for j, names in enumerate((a, b, c)):
            if not names or len(set(names)) != len(names):
                raise ValueError("Invalid feature")
            for r, n in enumerate(names):
                scores[j, i, ids[n]] = np.exp(-0.127 * r)
    return scores, reg * 0.01


def scale(x):
    return x / np.maximum(1.0e-7, np.partition(x, -5, axis=1)[:, -5:].mean(1, keepdims=True))


def terms(d, fit, val, q):
    (anc, mod, qw), reg = lexicon(d)
    x = d.x[q]
    tf = d.x[fit].sum(0)
    den = x / (tf + 30) ** 0.18
    den /= den.sum(1, keepdims=True)
    s, h = topics(d)
    th = s / s.sum(1, keepdims=True).clip(1)
    topic = (den @ th) @ h.T
    a, b, c = den @ anc, den @ mod, den @ qw
    source = prob(d.x, fit, val)[np.unique(d.group[val], return_index=True)[1]]
    return a, b, c, topic, source[:, None], den @ reg[:, None]
