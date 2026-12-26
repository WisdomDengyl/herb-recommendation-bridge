"""Estimate a shifted component from unlabeled symptom sets only.

The identifiable quantity is the train-to-query density ratio. We make the
additional assumption that the query's least-enriched profiles have negligible
mass in the extra component once ordinary block variation is accounted for.
"""

import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from scipy.optimize import minimize, brentq


def _low_ratio(a, b):
    """Cross-fit a symptom shift direction, then count the bottom quartile."""
    z = np.concatenate([a, b])
    labels = np.arange(len(z)) >= len(a)
    fold = np.arange(len(z)) % 4
    s = np.empty(len(z))
    for j in range(4):
        keep = fold != j
        left = z[keep & ~labels].sum(0)
        right = z[keep & labels].sum(0) * (len(a) / len(b))
        direction = np.log((right + 30.0) / (left + 30.0))
        s[~keep] = (z[~keep] @ direction) / np.sqrt(z[~keep].sum(1).clip(1))
    cutoff = np.quantile(s, 0.25)
    # Split tied profiles evenly without using their position or domain.
    w = (s < cutoff).astype(float)
    tied = s == cutoff
    if np.any(tied):
        w[tied] = np.clip((0.25 * len(s) - w.sum()) / tied.sum(), 0.0, 1.0)
    return float(w[labels].mean() / max(w[~labels].mean(), 1.0e-8))


def estimate(x, fit, val):
    a, b = x[fit], x[val]
    low = _low_ratio(a, b)
    controls = []
    for block in np.array_split(np.arange(len(a)), max(2, round(len(a) / len(b)))):
        other = np.ones(len(a), bool)
        other[block] = False
        controls.append(_low_ratio(a[other], a[block]))
    reference = float(np.mean(controls))
    return float(np.clip(1 - low / max(reference, 0.1), 0, 0.60)), low, reference


def _design(a, b):
    z = np.concatenate([a, b])
    length = z.sum(1).clip(1)
    count = np.eye(5)[np.minimum(length.astype(int) - 1, 4)]
    # A single-symptom count spike can also occur for training-style blocks.
    # Use a shrunk offset, keeping most main effects common with multi rows.
    singleton = z * (length == 1)[:, None]
    pairs = np.triu(z.T @ z, 1)
    left, right = np.nonzero(pairs >= 4)
    Z = sparse.csr_matrix(z, dtype=float)
    cross = Z[:, left].multiply(Z[:, right])
    return sparse.hstack(
        [np.ones((len(z), 1)), count, Z, 0.49 * sparse.csr_matrix(singleton), 0.66 * cross],
        format="csr",
    )


def prob(x, fit, val):
    """Unsupervised mixture estimate for every row of val, in the same order."""
    fit = np.asarray(fit, dtype=int)
    val = np.asarray(val, dtype=int)
    if not len(fit) or not len(val) or np.intersect1d(fit, val).size:
        raise ValueError("Require nonempty disjoint fit/query sets")
    alpha = estimate(x, fit, val)[0]
    if alpha < 1.0e-4:
        return np.zeros(len(val), dtype="f")
    a, b = x[fit], x[val]
    M = _design(a, b)
    t = np.r_[np.zeros(len(a)), np.ones(len(b))]
    offset = np.log(len(b) / len(a)) + np.log1p(-alpha)
    reg = np.ones(M.shape[1]) * 0.95
    reg[0] = 0.015

    # Ratio R(x) = (1-alpha) + alpha * q_shift(x)/q_fit(x).
    # Model log odds inside query as linear in co-occurrence features.
    def loss(theta):
        u = M @ theta
        logits = offset + np.logaddexp(0.0, u)
        obj = (np.logaddexp(0.0, logits) - t * logits).sum() + 0.5 * np.dot(reg * theta, theta)
        grad = M.T @ ((expit(logits) - t) * expit(u)) + reg * theta
        return obj, grad

    init = np.zeros(M.shape[1])
    init[0] = logit(alpha)
    freq = a.sum(0)
    ratio = (b.sum(0) * len(a) / len(b) + 20) / (freq + 20)
    init[6 : 6 + len(freq)] = np.log(ratio)
    result = minimize(
        loss, init, method="L-BFGS-B", jac=True, options={"maxiter": 110, "ftol": 1.0e-10}
    )
    u = (M @ result.x)[len(a) :]
    c = brentq(lambda h: expit(u + h).mean() - alpha, -100.0, 100.0)
    return expit(u + c).astype("f")
