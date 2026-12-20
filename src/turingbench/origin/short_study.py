"""Refit the post-hoc length calibration from anonymous scores and replay all text checks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import direct, review_metrics, segments, short_inputs
from . import short_text as short
from .catalog import RESULTS, load_json, matrix, save_json, schema, sha256
from .decision import decide, gates
from .evidence import calibrated
from .metrics import calibration_bins, interval, thresholds
from .routes import MIN_CONFIDENCE
from .writing import TEXT_DOMAINS

ENGINES = ("direct", "review")
SCORES = (
    "auc",
    "brier",
    "ece",
    "fpr",
    "tpr",
    "coverage",
    "issued_fpr",
    "issued_tpr",
    "human_as_human",
    "model_as_human",
)
EVER = ("ever_fpr", "ever_tpr", "ever_human_correct", "ever_model_as_human", "opposite", "changed")


@lru_cache(maxsize=12)
def config(d):
    return load_json(short.FOLDER / f"{d}.json")


def build(d, cases, scores):
    assignment = short.division(r["group"] for r in cases)
    partitions = {k: [r for r in cases if assignment[r["group"]] == k] for k in ("curve", "tail")}
    if any(r["split"] != "cal" for r in cases):
        raise ValueError("Only independent calibration cases may be used")
    points = [(y, scores[r["case"], y][k]) for r in partitions["curve"] for y in (0, 1) for k in short.VIEWS]
    curve = short.fit(
        [y for y, t in points], [t["margin"] for y, t in points], [t["desc"] for y, t in points]
    )
    y = []
    extreme = []
    for row in partitions["tail"]:
        for j in (0, 1):
            q = scores[row["case"], j]
            values = [calibrated(q[k]["margin"], short.parameters(curve, q[k]["desc"])) for k in short.VIEWS]
            y.append(j)
            extreme.append(min(values) if j else max(values))
    cut = thresholds(y, extreme)
    m = {k: dict(groups=len({r["group"] for r in part}), pairs=len(part)) for k, part in partitions.items()}
    dev = direct.artifacts(d)[0]["direct"]["dev_auc"]
    blocked = gates(dev, schema(d), dict(slope=max(curve["coefficient"][5:])))
    if min(v["groups"] for v in m.values()) < 5:
        blocked.append("cal_groups")
    if min(v["pairs"] for v in m.values()) < 30:
        blocked.append("cal_small")
    profile = dict(
        version=short.VERSION,
        dev_auc=dev,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        input=schema(d)["sha256"],
        curve=curve,
        **cut,
        blockers=sorted(set(blocked)),
        samples=m,
        split=assignment,
        views=list(short.VIEWS),
    )
    return profile


def calibration(d):
    scores = short_inputs.inputs(d)
    cases = matrix(d, ["cal"])
    profile = build(d, cases, scores)
    save_json(short.FOLDER / f"{d}.json", profile)
    print(d, profile["samples"], profile["blockers"], round(profile["high"], 4), flush=True)


def evaluate(engine, d, q, confidence=None, *, refit=None, prior=0.5):
    if engine == "direct":
        cfg = direct.artifacts(d)[0]["direct"]
    elif engine == "review":
        cfg = short.mapping(config(d) if refit is None else refit, q["desc"])
    else:
        raise ValueError("Unknown engine")
    p = calibrated(q["margin"], cfg)
    if len(q["removed"]) != (q["parts"] if q["parts"] > 1 else 0):
        raise ValueError("Missing perturbations")
    audit = segments.checks(q["codes"], q["margin"], q["removed"])
    flags = list(q["flags"]) + segments.support_flags(audit, p)
    if confidence is not None and confidence < MIN_CONFIDENCE:
        flags.append("route")
    adjusted = p if prior == 0.5 else calibrated(q["margin"], cfg, prior)
    verdict, causes = decide(cfg, p, adjusted, flags)
    return p, cfg["high"], verdict, causes


def one_view(engine, d, items, view):
    stats = Counter()
    p = []
    high = []
    labels = []
    wrong = 0
    missing = 0
    for v, route in items:
        domain = d if view != "auto" else route["predicted"]
        if domain not in TEXT_DOMAINS:
            score, gate, outcome, flags = 0.5, 1.0, "uncertain", ["unavailable"]
            missing += 1
        else:
            score, gate, outcome, flags = evaluate(
                engine, domain, v[view], route["confidence"] if view == "auto" else None
            )
        p.append(score)
        high.append(gate)
        labels.append(outcome)
        stats.update(flags)
        wrong += int(domain != d and outcome != "uncertain")
    return (
        p,
        np.asarray(high),
        labels,
        dict(rejections=dict(stats), wrong_domain_issued=wrong, unavailable=missing),
    )


def verify_primary(d, split, view, metrics):
    if split != "test" or view != "native":
        return
    original = direct.artifacts(d)[1]
    discrepant = [
        k
        for k in SCORES
        if k not in ("human_as_human", "model_as_human") and abs(original[k] - metrics[k]) > 1e-12
    ]
    if discrepant:
        raise ValueError(f"Official direct metrics changed for {d}: {discrepant}")


def refit_gap(saved, fitted):
    """Allow optimizer round-off for diagnostics, never replace published cutoffs on replay."""
    values = []
    for profile in (saved, fitted):
        curve = profile["curve"]
        values.append(
            [profile["low"], profile["high"], curve["location"], curve["scale"], *curve["coefficient"]]
        )
    if any(set(profile["curve"]) != {"coefficient", "location", "scale"} for profile in (saved, fitted)):
        raise ValueError("Unexpected curve parameters")
    stable = lambda x: {k: v for k, v in x.items() if k not in ("low", "high", "curve")}
    if stable(saved) != stable(fitted) or any(len(x) != 12 for x in values):
        raise ValueError("Mismatched calibration metadata")
    delta = np.abs(np.subtract(*values))
    if not np.all(np.isfinite(delta)) or np.any(delta > 1e-8):
        raise ValueError("Mismatched calibration")
    return dict(max_threshold=float(delta[:2].max()), max_curve=float(delta[2:].max()))


def study(d, auto, draws=1000):
    data = short_inputs.inputs(d)
    refit_gap(config(d), build(d, matrix(d, ["cal"]), data))
    rows = matrix(d, ("test", "external"))
    output = {"domain": d, "scores": [], "deltas": [], "multiple": []}
    estimates = defaultdict(dict)
    for split in ("test", "external"):
        subset = [(r, y) for r in rows if r["split"] == split for y in (0, 1)]
        if not subset:
            continue
        groups = [r["group"] for r, y in subset]
        y = np.array([side for r, side in subset])
        obs = [(data[r["case"], j], auto[r["case"], j]) for r, j in subset]
        outputs = defaultdict(list)
        for view in [*short.VIEWS, "equal", "auto"]:
            verdicts = {}
            for engine in ENGINES:
                p, high, labels, extra = one_view(engine, d, obs, view)
                verdicts[engine] = labels
                if view in short.VIEWS:
                    outputs[engine].append(labels)
                metrics, dist = review_metrics.assess(y, p, groups, high, labels, draws)
                if engine == "direct":
                    verify_primary(d, split, view, metrics)
                output["scores"].append(
                    dict(
                        split=split,
                        view=view,
                        engine=engine,
                        **metrics,
                        **extra,
                        calibration=calibration_bins(y, p),
                    )
                )
                if split == "test":
                    estimates[view, engine] = dist
            delta, dist = review_metrics.compare(y, verdicts["review"], verdicts["direct"], groups, draws)
            output["deltas"].append(dict(split=split, view=view, **delta))
            if split == "test":
                estimates[view, "delta"] = dist
        for engine in ENGINES:
            multi, dist = review_metrics.multiple(y, groups, outputs[engine], draws)
            output["multiple"].append(dict(split=split, engine=engine, **multi))
            if split == "test":
                estimates["multiple", engine] = dist
    save_json(RESULTS / "short-text" / f"{d}.json", output)
    return output, estimates


def pooled(values):
    return {
        k: interval(np.mean([a[k] for a in values], axis=0))
        for k in set.intersection(*(set(v) for v in values))
    }


def macro(outputs, dists):
    out = []
    for view in [*short.VIEWS, "equal", "auto", "multiple"]:
        for engine in ENGINES:
            category = "multiple" if view == "multiple" else "scores"
            selected = [
                next(
                    r
                    for r in o[category]
                    if r["split"] == "test" and r.get("view", "multiple") == view and r["engine"] == engine
                )
                for o in outputs
            ]
            names = EVER if view == "multiple" else SCORES
            dist = [est[view, engine] for est in dists]
            row = dict(
                engine=engine,
                view=view,
                n=sum(r["n"] for r in selected),
                domains=len(selected),
                interval=pooled(dist),
                **{k: float(np.mean([r[k] for r in selected])) for k in names},
            )
            if view != "multiple":
                row.update(
                    {
                        k: sum(o[k] for o in selected)
                        for k in ("accepted", "errors", "wrong_domain_issued", "unavailable")
                    }
                )
            out.append(row)
        if view != "multiple":
            deltas = [
                next(r for r in o["deltas"] if r["split"] == "test" and r["view"] == view) for o in outputs
            ]
            out.append(
                dict(
                    engine="review-minus-direct",
                    view=view,
                    interval=pooled([est[view, "delta"] for est in dists]),
                    **{k: float(np.mean([r[k] for r in deltas])) for k in review_metrics.METRICS},
                )
            )
    return out


def main(draws=1000):
    auto = short_inputs.routes()
    outputs = []
    dists = []
    for d in sorted(TEXT_DOMAINS):
        q, dist = study(d, auto, draws)
        outputs.append(q)
        dists.append(dist)
        print(d, len(q["scores"]), flush=True)
    summary = macro(outputs, dists)
    save_json(RESULTS / "short-macro.json", summary)
    for v in summary:
        if v["engine"] in ENGINES:
            print(
                v["engine"],
                v["view"],
                {
                    k: round(v[k], 4)
                    for k in ("auc", "coverage", "issued_fpr", "issued_tpr", "ever_fpr", "ever_tpr")
                    if k in v
                },
            )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("calibrate", "summary"))
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "calibrate":
            for d in sorted(TEXT_DOMAINS):
                calibration(d)
        else:
            main()
