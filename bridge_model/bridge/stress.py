"""Isolate sensitivity of the title correction to unlabeled cohort composition."""

from features import Inputs, np, load, boost, prob, json, values, top
from official import OUT
import bands
from conditional_band import prior


def test():
    d = Inputs()
    rng = np.random.default_rng(42)
    ratio = (4 * d.x[d.test].sum(0) + 30) / (d.x[d.train].sum(0) + 30)
    mass = np.exp(2 * (d.x[d.test] @ np.log(ratio)).clip(-2, 3))
    rows = []
    for tag, fit, val in d.splits():
        if tag == "test":
            break
        q, r = d.group_rows(val)
        m = load(q, tag, "mix")
        fixed = boost(d, fit, val, q, m["blend"] * m["style"])
        for j in range(3):
            # The injected examples enter only the unlabeled query marginal.
            x = d.x.copy()
            remove = rng.choice(val, 1800, replace=False)
            new = rng.choice(d.test, 1800, replace=False, p=mass / mass.sum())
            x[remove] = d.x[new]
            keep = ~np.isin(val, remove)
            gate = prob(x, fit, val)
            a = bands.prior(x, d.y, d.herbs, fit, val)
            b = prior(x, d.y, d.herbs, fit, val, gate, a)
            z = bands._estimate(d.y[fit], d.herbs, fit, val)
            _, h = bands._marginal_and_graph(x, d.y[fit], fit, val, z)
            stroke = 1 + z["simple"] + 0.5 * h @ z["simple"]

            def score(mult):
                ids = top(fixed * mult)[r[keep]]
                return float(values(d.y[val[keep]], ids).mean())

            rows.append(
                dict(
                    fold=tag,
                    trial=j,
                    n=int(keep.sum()),
                    mean_membership=float(gate.mean()),
                    unchanged=score(1.0),
                    stroke_graph=score(stroke),
                    old=score(a),
                    conditional=score(b),
                )
            )
        print("Stress fold", tag, flush=True)

    def summary(sub):
        return dict(
            wins=sum(t["conditional"] > t["old"] for t in sub),
            **{
                k: float(np.mean([t[k] for t in sub]))
                for k in ["unchanged", "stroke_graph", "old", "conditional"]
            }
        )

    report = dict(all=summary(rows), last=summary(rows[-3:]), draws=rows)
    print(report["all"], report["last"], flush=True)
    (OUT / "stress.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    test()
