"""Sparse regression, item graph propagation and a similarity kernel over symptoms."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
import argparse
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from official import Inputs, burst_labels, top, values, save_scores, WORK


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1.0e-5)


def ease(y, lam=530):
    gram = (y.T @ y).toarray()
    gram.flat[:: len(gram) + 1] += lam
    p = solve(gram, np.eye(len(gram), dtype="f"), assume_a="pos")
    w = -p / p.diagonal()
    np.fill_diagonal(w, 0)
    return w


def regress(tr, te, targets, lam):
    gram = tr.T @ tr
    coeff = tr.T @ targets
    if sparse.issparse(gram):
        gram = gram.toarray()
    if sparse.issparse(coeff):
        coeff = coeff.toarray()
    gram.flat[:: len(gram) + 1] += lam
    return te @ solve(gram, coeff, assume_a="pos")


def graph_features(x, fit, sem):
    idf = 1 + np.log((1 + len(fit)) / (x[fit].sum(0) + 1))
    t = unit(x * idf)
    n = x.sum(1, keepdims=True)
    base = sparse.csr_matrix(
        np.column_stack((0.65 * x, t, 12 * np.ones_like(n), np.log(n) * 0.65, 0.75 * (n > 1)))
    )
    cov = x[fit].T @ x[fit]
    a, b = np.where(np.triu(cov, 1) >= 8)
    pair = sparse.csr_matrix((x[:, a] * x[:, b]) * 0.48)
    vec = unit(sem - sem.mean(0))
    return sparse.hstack(
        [base, pair, sparse.csr_matrix(0.48 * unit(t @ vec))], format="csr", dtype="f"
    )


def score(d, fit, q):
    x = d.x
    y = d.y[fit]
    labels = y - 0.73 * burst_labels(y, fit)
    w = 2 / (5 + y.sum(1, keepdims=True))
    benefit = sparse.csr_matrix(labels * w)
    z = graph_features(x, fit, d.semb)
    small = regress(z[fit], z[q], benefit, 4.4)
    large = regress(z[fit], z[q], benefit, 14.5)
    prop = ease(sparse.csr_matrix(labels))
    ridge = 0.65 * small + 0.35 * large
    collaborative = (ridge + 0.48 * ridge @ prop) / 1.36
    # Denoise the symptom-to-herb coefficient matrix through joint multi-label shrinkage.
    weighted = sparse.csr_matrix(labels * (w / w.mean()))
    smooth = ease(weighted, 390.0)
    sg = (large + 0.8 * large @ smooth) / 1.6
    # Nonparametric evidence. Pool matching sets more aggressively for high support.
    basic = sparse.csr_matrix(unit(x))
    sim = (basic[q] @ basic[fit].T).tocsr()
    sim.data **= 5
    mass = sim.sum(1).A
    emp = ((sim @ benefit).toarray() + 18 * collaborative) / (mass + 18)
    # Cross-symptom smoothing using co-use and the contest-supplied name vectors.
    sem = unit(d.semb - d.semb.mean(0))
    cf = unit((sparse.csr_matrix(x[fit]).T @ benefit).toarray() ** 0.5)
    ss = 0.6 * (cf @ cf.T) + 0.4 * (sem @ sem.T)
    np.fill_diagonal(ss, 0.0)
    ss = np.maximum(ss - 0.30, 0) ** 3
    ss /= ss.sum(1, keepdims=True).clip(1e-8)
    graph = unit(
        x @ np.column_stack([np.eye(x.shape[1], dtype="f"), sem * 0.55, 1.25 * ss, cf * 0.5])
    )
    zy = np.column_stack([graph, np.ones_like(graph[:, :1]) * 7, x * 0.35])
    low = regress(zy[fit], zy[q], benefit.toarray(), 7)
    graph_out = (low + 0.42 * low @ prop) / 1.28
    return {
        "ridge": ridge,
        "collab": collaborative,
        "weighted": sg,
        "kernel": emp,
        "smooth": graph_out,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    d = Inputs()
    for tag, fit, val in d.splits(args.test_only):
        q, rev = d.group_rows(val)
        scores = score(d, fit, q)
        save_scores(WORK / ("graph_" + tag + ".npz"), q, scores)
        if tag != "test":
            print(
                tag,
                {
                    k: round(float(values(d.y[val], top(v)[rev]).mean()), 6)
                    for k, v in scores.items()
                },
                flush=True,
            )
