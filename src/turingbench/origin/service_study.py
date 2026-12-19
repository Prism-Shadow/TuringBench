"""Paired follow-up on new service dialogues. The original reader and all thresholds stay fixed."""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import mean, median

import numpy as np

from . import review_metrics, short_inputs, short_study
from . import service_inputs as src
from .catalog import load_json, save_json, sha256
from .common import RELEASE, read
from .metrics import interval, paired

H = src.HUMAN
DRAWS = 2000
VIEWS = ("native", "prefix", "auto")
EFFECTS = ("auc", "brier", "coverage", "issued_fpr", "issued_tpr", "model_as_human")


def subjects():
    meta = load_json(src.META)
    data = next(
        r for r in read(RELEASE / "sources" / "files.jsonl.gz") if r["name"] == "audit-text/train.json.zip"
    )
    receipts = load_json(src.HOME / "service-answers.json")
    if (
        meta["version"] != src.VERSION
        or meta["source"] != data["sha256"]
        or receipts["measurements"] != sha256(src.OUTPUT)
        or receipts["inputs"] != sha256(src.META)
        or set(receipts["models"]) != set(src.MODELS)
    ):
        raise ValueError("External inputs or version changed")
    records = list(read(src.OUTPUT))
    expected = {H} | {src.key(m, k) for m in src.MODELS for k in src.kinds(m)}
    scores = short_inputs.inputs(src.TAG, src.RESULT, src.signature())
    stats = meta["stats"]
    if (
        len(records) != stats["study"]
        or len({r["page"] for r in records}) != len(records)
        or len({r["group"] for r in records}) != stats["groups"]
        or sum(r["strict"] for r in records) != stats["strict"]
    ):
        raise ValueError("Service study sample mismatch")
    for r in records:
        if set(r["sides"]) != expected or not r["sides"][H]["present"] or r["year"] >= 2022:
            raise ValueError("Incomplete or undated service record")
        for key, side in r["sides"].items():
            views = scores.pop((r["case"], key))
            if not side["present"]:
                if views or side["hit"]:
                    raise ValueError("Empty answer received a result")
                continue
            if set(views) != set(VIEWS):
                raise ValueError("Missing service condition")
            side["scores"] = {}
            for name, v in views.items():
                if v["desc"][0] != (min(15, side["units"]) if name == "prefix" else side["units"]):
                    raise ValueError("Length conflict")
                d, prob = src.D, None
                if name == "auto":
                    d, prob = side["route"]["domain"], side["route"]["probability"]
                out = short_study.evaluate("review", d, v, prob)
                side["scores"][name] = out[:3]
    if scores:
        raise ValueError("Excess reader scores")
    return records


def values(rows, which):
    return [r["sides"][which] for r in rows]


def components(rows, which):
    obs = values(rows, which)
    chars = [v["characters"] for v in obs]
    units = [v["units"] for v in obs]
    return dict(
        n=len(obs),
        hit=sum(v["hit"] for v in obs),
        missing=sum(not v["present"] for v in obs),
        clipped=sum(v["clipped"] for v in obs) if which != H else None,
        mean_chars=mean(chars),
        median_chars=median(chars),
        mean_units=mean(units),
        median_units=median(units),
        over15=sum(n > 15 for n in chars),
        over80=sum(n > 80 for n in chars),
        routes=dict(Counter(v["route"]["domain"] for v in obs if v["present"])),
    )


def assess(rows, which, view, draws):
    labels = [0, 1] * len(rows)
    groups = [r["group"] for r in rows for _ in range(2)]
    series = [r["sides"][key]["scores"][view] for r in rows for key in (H, which)]
    p, hi, decisions = zip(*series)
    stats, dist = review_metrics.assess(labels, p, groups, np.asarray(hi), decisions, draws)
    stats["by_model"] = dict(Counter(decisions[1::2]))
    stats["by_human"] = dict(Counter(decisions[::2]))
    return stats, dist


def delta(x, y):
    """y minus x on the exact same subjects. Both estimators seed on the sorted group vector."""
    a, dist_a = x
    b, dist_b = y
    if (a["n"], a["groups"]) != (b["n"], b["groups"]):
        raise ValueError("Different lengths or subjects")
    out = {}
    for k in EFFECTS:
        it = dict(difference=b[k] - a[k])
        if k in dist_a and k in dist_b:
            it["interval"] = interval(dist_b[k] - dist_a[k])
        out[k] = it
    return out


def compare(rows, which, other, view, draws):
    matched = [r for r in rows if all(r["sides"][k]["present"] for k in (which, other))]
    if not matched:
        return None
    a = assess(matched, which, view, draws)
    b = assess(matched, other, view, draws)
    transitions = Counter(
        r["sides"][which]["scores"][view][2] + "_to_" + r["sides"][other]["scores"][view][2] for r in matched
    )
    return dict(
        baseline=which,
        condition=other,
        view=view,
        pairs=len(matched),
        groups=a[0]["groups"],
        changes=delta(a, b),
        transitions=dict(transitions),
    )


def measured(rows, key, other, draws):
    """Missing outputs count as no hit and have length zero."""
    out = {}
    for field in ("hit", "units", "characters"):
        result = paired(
            [r["group"] for r in rows],
            [v[field] for v in values(rows, key)],
            [v[field] for v in values(rows, other)],
            ("service", key, other),
            draws=draws,
            tests=False,
        )
        result["baseline"] = result.pop("human")
        result["condition"] = result.pop("ai")
        result["higher"] = result.pop("ai_higher")
        out[field] = result
    return out


def study(records, draws):
    out = {}
    for name, part in (("all", records), ("strict", [r for r in records if r["strict"]])):
        if not part:
            raise ValueError("Empty check after screening")
        info = dict(
            n=len(part),
            groups=len({r["group"] for r in part}),
            new_staff=sum(r["new_staff"] for r in part),
            fields=dict(Counter(r["field"] for r in part)),
        )
        info["responses"] = {H: components(part, H)}
        info["versus_human"] = {}
        info["paired"] = []
        for model in src.MODELS:
            baseline = src.key(model, src.REGULAR)
            for kind in src.kinds(model):
                condition = src.key(model, kind)
                info["responses"][condition] = components(part, condition)
                selected = [r for r in part if r["sides"][condition]["present"]]
                scores = {v: assess(selected, condition, v, draws)[0] for v in VIEWS} if selected else {}
                info["versus_human"][condition] = dict(
                    scores=scores, outcomes=measured(part, H, condition, draws)
                )
                if condition == baseline:
                    continue
                diffs = {v: compare(part, baseline, condition, v, draws) for v in VIEWS}
                info["paired"].append(
                    dict(
                        baseline=baseline,
                        condition=condition,
                        decision=diffs,
                        outcomes=measured(part, baseline, condition, draws),
                    )
                )
        out[name] = info
    return dict(draws=draws, studies=out)


def main():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        report = study(subjects(), DRAWS)
        save_json(src.RESULT / "summary.json", report)
        for name, info in report["studies"].items():
            print(name, info["n"], info["groups"], flush=True)
            for k, r in info["versus_human"].items():
                print(k, {view: round(s["auc"], 4) for view, s in r["scores"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
