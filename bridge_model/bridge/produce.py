"""Development metrics, model comparison, and competition-format export."""

from features import Inputs, ROOT, SEMANTIC_DIR, json, np, top, values, sha256
from official import OUT
from rerank import build
import sys
from evaluate import paired, submit

sys.path.insert(0, str(ROOT))
from metrics import f1_at_5

DEST = OUT
FILES = {"bridge": "submission_bridge.csv", "focus": "submission_focus.csv"}


def candidates(parts):
    old = parts["base"]
    g = parts["g"]
    corrected = parts["corrected"]
    cold = parts["cold"]
    modern = parts["modern"]
    # Treat a shared correction as more reliable for the training-like part.
    main = (1 - g) * corrected + g * old + cold
    # Strong semantic contribution only on profiles with large density shifts.
    w = 0.80 * parts["gate"] ** 1.60
    # Focus variant leaves the original title calibration unchanged. Only low
    # support or above-threshold domain membership triggers reranking.
    cold_limited = cold * (parts["tail"] >= 0.025)
    light = 0.45 * np.maximum((g - 0.25) / 0.75, 0.0)
    return {
        "previous": parts["old"],
        "prior_only": corrected,
        "support_only": old + cold,
        "bridge": main + w * modern,
        "focus": old + cold_limited + light * modern,
        "without_context": main + w * parts["single"],
    }


def validate(d, scores):
    single = d.x[d.train].sum(1) == 1
    delta = np.log((d.x[d.test].mean(0) + 0.0007) / (d.x[d.train].mean(0) + 0.0007))
    selected = d.x[d.train] @ delta > 1.0
    rare = d.y[:, 500:].sum(1) > 0
    reference = np.concatenate(scores["previous"])
    report = {}
    for name, vs in scores.items():
        val = np.concatenate(vs)
        report[name] = dict(
            f1=float(val.mean()),
            folds=[float(z.mean()) for z in vs],
            single=float(val[single].mean()),
            multi=float(val[~single].mean()),
            shifted_profiles=float(val[selected].mean()),
            late_labels=float(val[rare].mean()),
            paired_vs_previous=paired(d, val - reference),
        )
        print(name, round(val.mean(), 7), np.round(np.mean(vs, axis=1), 6), flush=True)
    return dict(n_shift=int(selected.sum()), n_late=int(rare.sum()), methods=report)


def stats(d, pred, idx, gates):
    different = (np.sort(idx, axis=1) != np.sort(pred, axis=1)).any(1)
    return dict(
        changed=int(different.sum()),
        changed_p_above_half=int(different[gates > 0.5].sum()),
        changed_p_below_tenth=int(different[gates < 0.1].sum()),
        distinct_items=int(len(np.unique(idx))),
        records_with_item_seen_under_20_times=int((d.y.sum(0)[idx] < 20).any(1).sum()),
    )


def produce(test_only=False):
    d = Inputs()
    DEST.mkdir(exist_ok=True, parents=True)
    scores = {}
    report = dict(inputs=d.hashes, usage={}, gate={}, hashes={}, test={}, test_rows=len(d.test))
    for name in ["topics.json", "vocabulary.json"]:
        raw = (SEMANTIC_DIR / name).read_bytes()
        report["usage"][name] = json.loads(raw)["metadata"]
        report["hashes"][name] = sha256(raw).hexdigest()
    for tag, f, v in d.splits(test_only):
        parts, r = build(d, tag, f, v)
        models = candidates(parts)
        ids = {name: top(score)[r] for name, score in models.items()}
        gates = parts["g"][r, 0]
        report["gate"][tag] = {
            "mean": float(gates.mean()),
            "above_half": int((gates > 0.5).sum()),
            "below_tenth": int((gates < 0.1).sum()),
        }
        if tag == "test":
            # Export the reconstructed reference for comparison with its recorded hash.
            reference = ids["previous"]
            for k, idx in ids.items():
                report["test"][k] = stats(d, reference, idx, gates)
            for k, filename in FILES.items():
                report["hashes"][filename] = submit(DEST / filename, d, ids[k])
            report["variants_disagree"] = int(
                (np.sort(ids["bridge"]) != np.sort(ids["focus"])).any(1).sum()
            )
            report["test"]["reference_sha256"] = submit(
                DEST / "work" / "previous_rebuilt.csv", d, reference
            )
            report["test"]["reference_hash_matches"] = (
                report["test"]["reference_sha256"]
                == "674839be5e05270e8a71f8229bac126204ae755e0a232db90d6e572a176924bd"
            )
            print(report["test"], flush=True)
            continue
        truth = {int(i): set(np.flatnonzero(d.y[i])) for i in v}
        for key, p in ids.items():
            val = values(d.y[v], p)
            official = f1_at_5(dict(zip(v.tolist(), p.tolist())), truth)
            if abs(val.mean() - official) > 1.0e-12:
                raise ValueError("Metric mismatch")
            scores.setdefault(key, []).append(val)
    if not test_only:
        report["development"] = validate(d, scores)
    (DEST / ("test_manifest.json" if test_only else "validation.json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    produce("--test-only" in sys.argv)
