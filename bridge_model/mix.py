"""Combine itemwise utilities with history and query-specific priors."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
from official import WORK, save_scores
from bands import prior
from style import adapt


def load(q, tag, source):
    with np.load(WORK / (source + "_" + tag + ".npz")) as z:
        assert np.array_equal(z["idx"], q)
        return {k: z[k] for k in z.files if k != "idx"}


def calibrate(sc):
    # Same prediction scale per query, determined without query labels.
    positive = {k: v.clip(min=0) for k, v in sc.items()}

    def scale(v):
        return np.partition(v, -6, axis=1)[:, -6:].sum(1, keepdims=True).clip(0.001)

    return {k: v * (scale(positive["early"]) / scale(v)) for k, v in positive.items()}


def ensemble(d, q, score):
    c = calibrate(score)
    single = d.x[q].sum(1) == 1
    small = c["collab"] * 0.6 + c["weighted"] * 0.15 + c["kernel"] * 0.15 + c["smooth"] * 0.10
    net = 0.68 * c["early"] + 0.25 * c["mid"] + 0.07 * c["late"]
    # Single symptoms benefit more from a graph scaled to F1 utility.
    small = np.where(single[:, None], 0.75 * c["weighted"] + 0.25 * small, small)
    amount = np.where(single, 0.40, 0.60).astype("f")[:, None]
    base = (1 - amount) * small + amount * net
    return dict(linear=c["collab"], graph=small, network=net, blend=base)


def adjust(d, fit, val, q):
    first = np.unique(d.group[val], return_index=True)[1]
    assert np.array_equal(val[first], q)

    def compact(z):
        return (z[first] if z.ndim == 2 and len(z) > 1 else z).astype("f")

    band = compact(prior(d.x, d.y, d.herbs, fit, val))
    style = compact(adapt(d.x, d.y, d.herbs, fit, val))
    return band, style


def fit_all(d, test_only=False):
    for tag, fit, val in d.splits(test_only):
        q, rev = d.group_rows(val)
        score = {**load(q, tag, "graph"), **load(q, tag, "set")}
        models = ensemble(d, q, score)
        band, style = adjust(d, fit, val, q)
        save_scores(WORK / ("mix_" + tag + ".npz"), q, dict(**models, band=band, style=style))
        print(
            tag,
            "priors",
            np.round([band.min(), band.max(), style.min(), style.max()], 3),
            flush=True,
        )
