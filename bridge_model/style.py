"""Estimate source-specific multiplicative shifts using only official matrices.

The observed ingredient vocabulary is indexed roughly by first occurrence.
Here a recipe containing an ingredient high in the observed vocabulary is an
imperfect indicator of a different source. No mapping from names to eras, no
external data, and no supervised labels for source identity are used.
"""

import numpy as np
from scipy import sparse as sp


def _prepare(x, y, fit, query):
    """All label access is explicitly restricted to the training rows."""
    ys = sp.csr_matrix(y[fit], dtype=np.float32)
    n = ys.shape[0]
    Y = ys.multiply(2 / (5 + ys.sum(1).A)).tocsr()
    # Remove highly localized training peaks as a nuisance in the moment
    # estimates. No held-out row is included in any local count.
    rows, cols = ys.nonzero()
    f = ys.sum(axis=0).A1 / n
    ii = fit[rows]
    key = cols.astype(np.int64) * (int(fit.max()) + 200) + ii
    skey = np.sort(key)
    excess = np.zeros(len(rows), dtype=np.float32)
    for width in (20, 60):
        support = (
            np.searchsorted(fit, ii + width, side="right") - np.searchsorted(fit, ii - width) - 1
        )
        local = (
            np.searchsorted(skey, key + width, side="right")
            - np.searchsorted(skey, key - width)
            - 1
        )
        excess = np.maximum(excess, ((local / support.clip(1) - f[cols] - 0.10) / 0.35).clip(0, 1))
    Y.data *= 1 - excess
    source = sp.csr_matrix(x[fit], dtype=np.float32)
    dest = sp.csr_matrix(x[query], dtype=np.float32)

    def norm(a):
        return a.multiply(a.sum(axis=1).A.clip(1) ** -0.70).tocsr()

    X, Q = map(norm, (source, dest))
    px = X.mean(0).A1
    py = Y.mean(0).A1
    drift = Q.mean(0).A1 - px
    xx = (X.T @ X).toarray() / n - np.outer(px, px)
    xy = (X.T @ Y).toarray() / n - np.outer(px, py)
    pen = px.clip(0.001)
    slope = np.linalg.solve(xx + np.diag(0.003 * pen + 0.0005), xy)
    return X, Y, Q, px, py, drift, xx, xy, pen, slope, source, dest, ys


def _context(data, fit, width, offset):
    X, Y, _, px, py, _, xx, xy, _, slope = data[:10]
    n = X.shape[0]
    b = (fit + offset) // width
    agg = sp.csr_matrix((np.ones(n, np.float32), (b, np.arange(n))))
    count = agg.sum(axis=1).A
    bx = (agg @ X).toarray() - px * count
    by = (agg @ Y).toarray() - py * count
    cxx = bx.T @ bx / n
    cxy = bx.T @ by / n
    # Keep only cross-record moments. The same-record contribution
    # has already been fitted by the underlying recommendation model.
    resid = cxy - xy - (cxx - xx) @ slope
    return cxx, resid


def _local(data, fit):
    """Relate shifts in symptom prevalence to cross-record utility residuals."""
    _, _, _, _, py, drift, _, _, pen = data[:9]
    estimates = []
    for width in (45, 120):
        pairs = [_context(data, fit, width, o) for o in (0, width // 3, width * 2 // 3)]
        cxx, resid = [np.mean(z, axis=0) for z in zip(*pairs)]
        direction = np.linalg.solve(cxx + np.diag(0.8 * pen + 0.0005), drift)
        estimates.append(np.clip((direction @ resid) / (py + 0.0007), -0.35, 0.35))
    return np.mean(estimates, axis=0)


def _hierarchical(data, k):
    """Shrink each symptom's utility shift to the source-wide utility shift."""
    X, Y, Q, px, py, drift, _, _, pen, slope, _, _, ys = data
    proxy = ys[:, k:].sum(axis=1).A1 > 0
    if proxy.sum() < 80:
        return 0.0, np.zeros((1, len(py)), np.float32)
    xs = X[proxy]
    yp = Y[proxy]
    qz = xs.mean(0).A1
    pz = yp.mean(0).A1
    # Estimate mixture change by weighted projection onto the observed symptom
    # profile shift of the proxy group. Use no label-derived proxy on query rows.
    sig = qz - px
    direction = sig / (pen + 0.003)
    strength = float((drift @ direction) / (sig @ direction + 0.003))
    expected = py + sig @ slope
    # Condition on a rare label only to estimate effects on *other* labels.
    # Adjust total remaining F1 utility because the anchor takes up a slot.
    adj = pz[:k].sum() / expected[:k].sum().clip(1e-6)
    global_effect = np.clip((pz - adj * expected) / (py + 0.0025), -0.6, 1.2)
    observed = (xs.T @ yp).toarray()
    expmass = (xs.T @ xs).toarray() @ slope + np.outer(xs.sum(0).A1, py - px @ slope)
    pseudo = (0.002 + py) * 70
    local = (observed - adj * expmass + pseudo * global_effect) / (np.maximum(0, expmass) + pseudo)
    local[:, k:] = 0.0
    conditional = Q @ local / Q.sum(1).A.clip(0.5)
    return strength, np.clip(conditional, -0.6, 1.2)


def _components(x, y, fit, query):
    data = _prepare(x, y, fit, query)
    context = _local(data, fit)
    src, dst = data[10:12]
    ratio = (dst.sum(axis=0).A1 * (len(fit) / len(query)) + 10) / (src.sum(axis=0).A1 + 10)
    # Capped evidence for atypical records limits the impact of singleton symptoms.
    log_density = dst @ np.log(ratio.clip(0.33, 12)) - 0.20 * (dst.sum(axis=1).A1 - 1)
    evidence = 1 - np.exp(-np.maximum(log_density, 0))
    strength, conditional = zip(*(_hierarchical(data, k) for k in (450, 475)))
    mix = float(np.clip(np.mean(strength), 0, 0.55))
    gate = np.clip(mix * (0.70 + 0.90 * evidence), 0, 0.70)
    rare = np.mean(conditional, axis=0) * gate[:, None]
    # Both signals may respond to the same shift. Dampen context when the
    # vocabulary proxy strongly aligns with the aggregate observed drift.
    return 1.2 * (1 - mix) * context, rare, mix


def adapt(x, y, names, fit, query):
    """Return positive relative utility factors of shape (len(query), len(names)).

    Pass the full unlabeled query cohort, including repeated symptom combinations.
    row IDs in fit and query must be sorted, with no duplication or overlap.
    """
    fit = np.asarray(fit, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if len(names) != y.shape[1] or len(query) == 0 or len(fit) == 0:
        raise ValueError("Invalid vocabulary or empty partition")
    if np.any(np.diff(fit) <= 0) or np.any(np.diff(query) <= 0) or np.intersect1d(fit, query).size:
        raise ValueError("Need sorted, unique and disjoint partitions")
    context, rare, _ = _components(x, y, fit, query)
    return np.clip((1 + 0.4 * context) * (1 + rare), 0.56, 1.68).astype(np.float32)
