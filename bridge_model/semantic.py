"""Optional vocabulary-only language features. Never reads a target prescription."""

import json
from hashlib import sha256
import numpy as np
from official import SEMANTIC_DIR


def topics(d):
    raw = (SEMANTIC_DIR / "llm_features.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "c554af3ce3f7553494b2e595c7f24aba6eaa0c1981591ac2a3ca60252385f49e"
    ):
        raise ValueError("Unexpected vocabulary features")
    obj = json.loads(raw.decode("utf-8-sig"))
    groups = obj["topics"]
    s = np.zeros((len(d.sym), len(groups)), "f")
    h = np.zeros((len(d.herbs), len(groups)), "f")
    for i, g in enumerate(groups):
        for name in g["symptoms"]:
            s[d.sym.index(name), i] = 1
        for name in g["core"]:
            h[d.herbs.index(name), i] = 1.0
        for name in g["related"]:
            h[d.herbs.index(name), i] = 0.43
    return s, h


def features(d, fit, val, q):
    s, h = topics(d)
    x = d.x[q]
    u = x @ (s / s.sum(1, keepdims=True).clip(1) ** 0.65)
    u /= u.sum(1, keepdims=True).clip(1)
    affinity = u @ h.T
    # Discount tags of high degree relative to their chance occurrence.
    corrected = affinity - h.mean(1)
    # Truncated, smoothed odds of seeing symptoms in this query population.
    a = d.x[fit].sum(0)
    b = d.x[val].sum(0) * (len(fit) / len(val))
    ratio = (b + 30) / (a + 30)
    extra = (1 - 1.36 / ratio).clip(0, 0.85)
    shift = 1 - np.exp(x @ np.log1p(-extra))
    return corrected, shift[:, None]


def boost(d, fit, val, q, base):
    centered, extra = features(d, fit, val, q)
    return base * np.exp((0.12 + 0.60 * extra) * centered)
