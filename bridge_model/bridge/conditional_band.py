"""Estimate stroke-band marginal correction for the training-like component."""

import numpy as np
from scipy import sparse
import bands


def prior(x, y, names, fit, val, gate, original=None):
    """Use prior aligned with the full val rows, before combining repeated profiles.

    gate is a vector of probabilities aligned with val, typically domain_gate.prob.
    original is the standard 805-dimensional band prior and avoids recomputation.
    """
    gate = np.asarray(gate, dtype=float).reshape(-1)
    if len(gate) != len(val) or not np.all((gate >= 0) & (gate <= 1)):
        raise ValueError("Need one probability per query")
    # Small shifts also arise from title ordering. Suppress cross-domain
    # confounding only when the estimated shift exceeds ordinary variation.
    strength = float(np.clip((gate.mean() - 0.05) / 0.07, 0.0, 1.0))
    if strength == 0.0:
        if original is not None:
            return original
        return bands.prior(x, y, names, fit, val)
    labels = y[fit]
    z = bands._estimate(labels, names, fit, val)
    if z is None:
        return np.ones(y.shape[1], dtype="f")
    _, h = bands._marginal_and_graph(x, labels, fit, val, z)
    # Same nonnegative marginal projection with inverse source mixing.
    train = x[fit]
    query = x[val]
    xt = train / train.sum(1, keepdims=True).clip(1.0) ** 0.7
    xq = query / query.sum(1, keepdims=True).clip(1.0) ** 0.7
    mass = np.maximum(1.0 - strength * gate, 0.01)
    px = xt.mean(0, dtype="f8")
    pq = np.average(xq, weights=mass, axis=0)
    yy = sparse.csr_matrix(
        ((1 - 0.85 * z["peak"]).astype("f"), (z["r"], z["c"])), shape=labels.shape
    )
    py = yy.mean(0).A1
    sigma = np.sqrt(px * (1 - px) + 0.0015)
    cov = (sparse.csr_matrix(xt).T @ yy).toarray() / len(fit) - np.outer(px, py)
    c = cov / sigma[:, None]
    delta = (pq - px) / sigma
    w = (py / (py + 0.005)) ** 0.75
    boost = z["simple"]
    update = bands._nnls(c * w, delta - c @ boost) * w
    update *= min(1.0, 0.5 * np.linalg.norm(boost) / max(1.0e-9, np.linalg.norm(update)))
    combined = boost + update
    return np.clip(1.0 + combined + 0.5 * h @ combined, 0.65, 1.8).astype("f")
