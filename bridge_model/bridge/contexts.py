"""Generate groups of related vocabulary words from aggregate co-occurrence."""

from features import Inputs, SEMANTIC_DIR, json, np, prob


def make_groups(d):
    seen = set(d.keys)
    x = d.x
    g = prob(x, d.train, d.test)
    w = g * np.minimum(1.0, (x[d.test].sum(1) - 1).clip(0))
    target = x[d.test]
    # Accumulate only co-occurrences observed in multiple records.
    cross = target.T @ (target * w[:, None])
    np.fill_diagonal(cross, 0)
    cross[cross < 1.4] = 0
    mass = cross.sum(1)
    z = cross / (mass[None, :] + 12) ** 0.47
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(0.01)
    # Graph neighborhoods from pairs with substantial support.
    p = cross / (np.sqrt(mass[:, None] * mass[None, :]) + 12) ** 0.7
    idx = np.argsort(-p.ravel())
    groups = []
    for j in idx:
        u, v = np.unravel_index(j, p.shape)
        if p[u, v] <= 0 or len(groups) == 36:
            break
        if u >= v:
            continue
        neighbors = z[u] + z[v] + np.sqrt((z[u] * z[v]).clip(0))
        neighbors[[u, v]] = 0
        terms = [int(u), int(v)] + [int(i) for i in np.argsort(-neighbors)[:6] if neighbors[i] > 0]
        if len(terms) < 7 or tuple(sorted(terms)) in seen:
            continue
        if any(len(set(terms) & set(other)) >= 6 or {u, v} <= set(other[:2]) for other in groups):
            continue
        groups.append(terms)
    return [[d.sym[i] for i in r] for r in groups]


if __name__ == "__main__":
    d = Inputs()
    groups = make_groups(d)
    print(len(groups))
    for i, k in enumerate(groups):
        print(i, " ".join(k))
    SEMANTIC_DIR.mkdir(parents=True, exist_ok=True)
    (SEMANTIC_DIR / "groups.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8"
    )
