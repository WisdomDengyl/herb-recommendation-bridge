"""Infer a held-out title band from training labels and official herb names only.

The character sort operation uses the built-in Windows mainland Chinese stroke
collation. No external corpus or manually coded herb exceptions are used.
"""

import ctypes
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.linalg import solve


@lru_cache(None)
def _char_order(c):
    b = ctypes.create_string_buffer(128)
    n = ctypes.windll.kernel32.LCMapStringEx(
        "zh-CN_stroke", 0x400, c, len(c), b, len(b), None, None, 0
    )
    if n < 4:
        raise RuntimeError("Windows zh-CN_stroke sort key unavailable")
    return b.raw[0] - 192 + (b.raw[1] + b.raw[2] / 255) / 80


def _local(labels, fit, radius=60):
    """At each labeled positive compute local excess, excluding the row itself."""
    r, c = np.nonzero(labels)
    t = fit[r]
    k = c * (2 * int(fit[-1]) + 2) + t
    db = np.sort(k)
    n = np.searchsorted(fit, t + radius, "right") - np.searchsorted(fit, t - radius) - 1
    v = np.searchsorted(db, k + radius, "right") - np.searchsorted(db, k - radius) - 1
    p = labels.mean(0)[c]
    n = np.maximum(n, 1)
    q = v / n
    d = q - p
    z = d * np.sqrt(n / ((p + 0.006) * (1 - p).clip(0.01)))
    rel = np.clip(d / (1 - p).clip(0.02), 0, 1)
    w = (
        np.clip(rel / q.clip(0.0001), 0, 1)
        * np.clip((z - 2.5) / 3, 0, 1)
        * np.clip((rel - 0.05) / 0.15, 0, 1)
    )
    keep = (z > 5) & (d > 0.27)
    strength = np.zeros(labels.shape[1])
    np.maximum.at(strength, c[keep], d[keep])
    best = np.full(labels.shape[1], fit[-1] + 1)
    top = keep & (d >= strength[c])
    np.minimum.at(best, c[top], t[top])
    return r, c, w, strength, best


def _anchors(order, best, strength):
    cand = np.flatnonzero(strength > 0.27)
    cand = cand[np.argsort(best[cand])]
    if not len(cand):
        return cand
    # Maximum-weight near-monotone subsequence of independent herb peaks.
    score = strength[cand] ** 1.5
    prev = np.full(len(cand), -1, dtype=int)
    for i, a in enumerate(cand):
        feasible = np.flatnonzero(order[cand[:i]] <= order[a] + 0.045)
        if len(feasible):
            prev[i] = feasible[score[feasible].argmax()]
            score[i] += score[prev[i]]
    selected = []
    i = score.argmax()
    while i >= 0:
        selected.append(cand[i])
        i = prev[i]
    return np.asarray(selected[::-1])


def _estimate(labels, names, fit, query):
    order = np.asarray([_char_order(h[0]) for h in names])
    r, c, w, strength, best = _local(labels, fit)
    chosen = _anchors(order, best, strength)
    if len(chosen) < 6:
        return None
    left = chosen[best[chosen] < query.min()]
    right = chosen[best[chosen] > query.max()]
    lo = order[left].max() if len(left) else 0.0
    hi = order[right].min() if len(right) else 50.0
    missing = (order > lo) & (order < hi)
    seen = (~missing) & (order < order[chosen].max() + 0.04) & (order > order[chosen].min() - 0.04)
    actual = np.interp(fit[r], best[chosen], order[chosen])
    near = np.abs(actual - order[c]) < 0.55
    counts = np.bincount(c, weights=w * near, minlength=labels.shape[1])
    p = labels.mean(0)
    mask = seen & (p > 0.006) & (p < 0.30)
    mass = (p - counts / len(labels)).clip(0)
    cap = (mass / 0.05) ** 0.85
    scale = counts[mask].sum() / max(cap[mask].sum(), 0.001)
    simple = missing * np.clip(cap * scale / len(query) / mass.clip(0.005), 0, 0.8)
    return dict(
        simple=simple,
        missing=missing,
        mass=mass,
        counts=counts,
        known=mask,
        lo=lo,
        hi=hi,
        peak=w,
        r=r,
        c=c,
    )


def _nnls(C, v, penalty=0.08):
    """Ridge-regularized nonnegative least squares by accelerated projected gradient."""
    m = C.shape[1]
    q = np.ones(m) / np.sqrt(m)
    for _ in range(12):
        b = C.T @ (C @ q)
        q = b / max(np.linalg.norm(b), 1.0e-10)
    step = 1 / (1.08 * np.linalg.norm(C @ q) ** 2 + penalty**2)
    solution = np.zeros(m)
    point = solution.copy()
    t = 1.0
    for _ in range(100):
        grad = C.T @ (C @ point - v) + penalty**2 * point
        new = np.maximum(0, point - step * grad)
        tnew = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        point = new + (t - 1) / tnew * (new - solution)
        t = tnew
        solution = new
    return solution


def _marginal_and_graph(x, labels, fit, query, z):
    """Estimate the unexplained symptom shift and residual herb co-prescription."""
    y = sparse.csr_matrix(
        ((1 - 0.85 * z["peak"]).astype("f"), (z["r"], z["c"])), shape=labels.shape
    )
    train_x = x[fit]
    test_x = x[query]
    xt = train_x / train_x.sum(1, keepdims=True).clip(1.0) ** 0.7
    xq = test_x / test_x.sum(1, keepdims=True).clip(1.0) ** 0.7
    px = xt.mean(0, dtype="f8")
    pq = xq.mean(0, dtype="f8")
    py = y.mean(0).A1
    sigma = np.sqrt(px * (1 - px) + 0.0015)
    cov = (sparse.csr_matrix(xt).T @ y).toarray() / len(fit) - np.outer(px, py)
    c = cov / sigma[:, None]
    delta = (pq - px) / sigma
    # Softly suppress high-variance estimates for rare herbs. Fit only the
    # portion of the symptom difference not explained by the title band.
    w = (py / (py + 0.005)) ** 0.75
    update = _nnls(c * w, delta - c @ z["simple"]) * w
    # The query mix can differ for reasons unrelated to titles. Limit its
    # additional correction to half the magnitude of the structural prior.
    limit = 0.5 * np.linalg.norm(z["simple"])
    update *= min(1.0, limit / max(1.0e-9, np.linalg.norm(update)))

    # Remove predictable co-occurrence due solely to shared symptoms.
    # H[k,j] estimates a change in k's relative F1 when j is upweighted.
    f = 2 / (5 + labels.sum(1))
    yw = y.multiply(f[:, None]).tocsr()
    design = sparse.csr_matrix(np.column_stack([xt, np.ones((len(fit), 1), "f")]))
    gram = (design.T @ design).toarray()
    gram.flat[:: len(gram) + 1] += 5.0
    gram[-1, -1] -= 4.99
    coef = solve(gram, (design.T @ y).toarray(), assume_a="pos")
    residual = (yw.T @ y).toarray() - (yw.T @ design) @ coef
    H = residual / (yw.sum(0).A1[:, None] + 3.0)
    np.fill_diagonal(H, 0.0)
    return update, H


def components(x, y, names, fit, query):
    """Return additive relative changes before converting to score multipliers."""
    fit = np.asarray(fit, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if (
        not fit.size
        or not query.size
        or np.intersect1d(fit, query).size
        or (np.diff(fit) <= 0).any()
        or (np.diff(query) <= 0).any()
    ):
        raise ValueError("Fit and query rows must be nonempty, increasing and disjoint")
    labels = y[fit]
    z = _estimate(labels, names, fit, query)
    empty = np.zeros(y.shape[1], dtype="f")
    if z is None:
        return empty, empty, empty
    update, H = _marginal_and_graph(x, labels, fit, query, z)
    boost = z["simple"]
    graph = 0.5 * (H @ (boost + update))
    return boost, update, graph


def prior(x, y, names, fit, query):
    """Return one multiplier per herb. Use every query row, including repeated profiles."""
    boost, update, graph = components(x, y, names, fit, query)
    return np.clip(1 + boost + update + graph, 0.65, 1.8).astype("f")
