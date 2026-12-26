"""Use conditional cohort adjustment + a sparse, independent vocabulary channel."""

from features import SEMANTIC_DIR, json, sha256, np, scale, load, terms, boost
from conditional_band import prior


def graph_topics(d, q):
    raw = (SEMANTIC_DIR / "topics.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "7564646874b5b14c3ea964c089eb21fd8270adbd62e169e1325983bb58011183"
    ):
        raise ValueError("Topic features changed")
    data = json.loads(raw)["topics"]
    S = np.zeros((len(d.sym), len(data)), dtype="f")
    H = np.zeros((len(data), len(d.herbs)), dtype="f")
    for j, (words, ranked) in enumerate(data):
        for k, word in enumerate(words):
            S[d.sym.index(word), j] = 1.0 if k < 2 else 0.46 * 0.9 ** (k - 2)
        for k, herb in enumerate(ranked):
            H[j, d.herbs.index(herb)] = np.exp(-0.108 * k)
    hit = d.x[q] @ S
    # Prefer joint matches. A single match is insufficient for strong context.
    affinity = hit**4
    affinity /= affinity.sum(1, keepdims=True).clip(1e-6)
    reliability = np.clip((hit.max(1, keepdims=True) - 0.75) / 1.25, 0.0, 1.0)
    return scale(affinity @ H), reliability


def preferences(d):
    # Broad popularity tiers generated from the vocabulary in the first version.
    rows = json.loads((SEMANTIC_DIR / "llm_features.json").read_text(encoding="utf-8-sig"))[
        "prevalence"
    ]
    pop = np.zeros(len(d.herbs), dtype="f")
    for tier, names in zip([1.0, 0.65, 0.32], rows):
        for herb in names:
            pop[d.herbs.index(herb)] = tier
    return pop


def build(d, tag, fit, val):
    q, r = d.group_rows(val)
    m = load(q, tag, "mix")
    raw = m["blend"] * m["style"] * m["band"]
    old = boost(d, fit, val, q, raw)
    a, b, c, t, g, lang = terms(d, fit, val, q)
    cohort = g[r, 0]
    band = prior(d.x, d.y, d.herbs, fit, val, cohort, m["band"])
    corrected = scale(old * (band / m["band"]))
    x = d.x[q]
    freq = d.x[fit].sum(0)
    support = np.bincount(d.group[fit], minlength=d.group.max() + 1)[d.group[q]][:, None]
    rarity = x @ (18 / (18 + freq))[:, None] / x.sum(1, keepdims=True)
    tail = rarity * (15 / (15 + support))
    cold = 0.18 * tail * scale(a)
    # Independent contemporary language features, not conditional on old Top-K.
    ctx, w = graph_topics(d, q)
    popularity = preferences(d)
    mod = 0.44 * b + 0.38 * c + 0.18 * t
    # Weak smoothing avoids eliminating low-count candidates during transfer.
    freq_prior = (d.y[fit].mean(0) + 0.012) ** 0.105
    prior_weight = freq_prior * (0.85 + 0.52 * popularity)
    single = scale(mod * prior_weight)
    context = scale(ctx * prior_weight)
    modern = (1 - 0.49 * w) * single + 0.49 * w * context
    # Do not apply the title correction twice. Retain some base-model mass
    # for every query, even when estimated membership approaches one.
    p = (g * (0.64 + 0.48 * lang)).clip(0, 0.96)
    gate = p**1.5 / (1.36 - p)
    return (
        dict(
            raw=raw,
            old=old,
            corrected=corrected,
            cold=cold,
            modern=modern,
            single=single,
            context=context,
            gate=gate,
            g=g,
            weight=w,
            anc=a,
            lang=lang,
            base=scale(old),
            tail=tail,
            band=band / m["band"],
        ),
        r,
    )
