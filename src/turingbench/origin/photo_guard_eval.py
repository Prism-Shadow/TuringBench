"""Score the paired and single-class image collections without changing the original results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

from . import photo_fit as fit
from . import photo_guard as guard
from . import photo_inputs, photo_review, predictions, realism, review_metrics, transfer
from . import photo_views as views
from .catalog import RESULTS, matrix, save_json
from .classify import artifacts, input_flags
from .common import uid
from .decision import decide
from .evidence import VERSION, calibrated
from .metrics import calibration_bins, thresholds

TASK = "photo"
FOLDER = RESULTS / "photo-review"
AUGMENTED = ("review", "joint")
SINGLES = ("unrated", "historical", "synthbuster", "lens")


def family_key(family):
    return "guard-" + family


def retained(rows):
    return [r for r in rows if r["split"] not in ("train", "dev", "cal")]


def point(family, r, k):
    return uid("photo-exposure", family, r["case"], r["role"], k)


@lru_cache(maxsize=3)
def retrieved(family):
    older = {}
    if family == "paired":
        stored = predictions.replay(TASK)
        for r in matrix(TASK, ["test"]):
            values = {"human": r["x"][0], "primary": r["x"][1], **r.get("other", {})}
            for role, x in values.items():
                k = (r["case"], role, "native")
                older[k] = (x, stored[uid(VERSION, TASK, x)]["margin"])
    if family == "rated":
        items = list(photo_review.items("otani"))
        margins = transfer.predictions("otani", "lora", TASK, items)
        for q, z in zip(items, margins, strict=True):
            role = "human" if q["model"] == realism.HUMAN else q["model"]
            k = (q["case"], role, "native" if q["variant"] == "native" else "half")
            older[k] = (q["x"], z)
    return older


def tasks(family, rows):
    ready = retrieved(family)
    old = {}
    jobs = []
    for r in rows:
        for k, x in sorted(r["measurements"].items()):
            key = (r["case"], r["role"], k)
            ident = point(family, r, k)
            if key in ready:
                expected, z = ready[key]
                if x != expected:
                    raise ValueError("Different image transformation")
                old[ident] = z
            else:
                jobs.append(dict(uid=ident, x=x))
    if len(old) != len(ready) or len({j["uid"] for j in jobs}) != len(jobs):
        raise ValueError("Incomplete or duplicate image request")
    return old, jobs


def reader(name, raw=False):
    family = name.removeprefix("guard-")
    if raw or family not in photo_inputs.FAMILIES:
        raise ValueError("Wrong image request")
    return tasks(family, retained(fit.inputs(family)))[1]


def lora(family, rows):
    old, jobs = tasks(family, rows)
    scores = transfer.predictions(family_key(family), "lora", TASK, jobs)
    return {**old, **{v["uid"]: z for v, z in zip(jobs, scores, strict=True)}}


def online_keys(name):
    if name not in views.STRESS:
        raise ValueError("Unsupported image history")
    if name == "native":
        return guard.ONLINE
    return name, name + "_jpeg", name + "_half"


def verify_thresholds(rows):
    """Replay the exact tail rule using the published margins, keeping each image together."""
    cal = guard.config()["calibration"]
    pairs = [r for r in rows if r["split"] == "cal"]
    if len(pairs) != 1492 or len(set(q["case"] for q in pairs)) != 746:
        raise ValueError("Different calibration assignment")
    y = [int(r["role"] != "human") for r in pairs]
    for engine in guard.METHODS:
        extreme = []
        for r, label in zip(pairs, y, strict=True):
            values = [calibrated(at(r, k)[engine], cal[engine]) for k in views.CHANGES]
            extreme.append(min(values) if label else max(values))
        cut = thresholds(y, extreme)
        if any(abs(cal[engine][k] - v) > 1e-10 for k, v in cut.items()):
            raise ValueError("Inconsistent image threshold")


def at(r, k):
    return guard.ratios(dict(zip(views.BACKBONES, r["margins"][k], strict=True)))


def compute(family, r, original):
    cals = guard.config()["calibration"]
    s, ref, cfg, _ = artifacts(TASK)
    primary = cfg["lora"]
    per_view = {}
    for k, x in r["measurements"].items():
        p = calibrated(original[point(family, r, k)], primary)
        verdict = decide(primary, p, p, input_flags(x, s, ref, cfg))[0]
        result = {"lora": (p, primary["high"], verdict)}
        for name, z in at(r, k).items():
            cal = cals[name]
            prob = calibrated(z, cal)
            result[name] = (prob, cal["high"], guard.outcomes(prob, prob, cal))
        if k in views.STRESS:
            seq = [at(r, key) for key in online_keys(k)]
            report = guard.result(cals, {m: [v[m] for v in seq] for m in guard.METHODS})
            score = report["probability"]
            if score != result["ensemble"][0]:
                raise ValueError("Online photo review disagrees")
            result["review"] = (score, cals["ensemble"]["high"], report["decision"])
            result["joint"] = (p, primary["high"], guard.unanimous([verdict, report["decision"]]))
        per_view[k] = result
    return per_view


def populations(family, rows):
    if family in ("paired", "rated"):
        lookup = defaultdict(dict)
        for r in rows:
            if r["role"] in lookup[r["case"]]:
                raise ValueError("Repeated photo")
            lookup[r["case"]][r["role"]] = r
        names = set(next(iter(lookup.values())))
        if "human" not in names or any(set(v) != names for v in lookup.values()):
            raise ValueError("Partial comparison")
        for m in sorted(names - {"human"}):
            pairs = [(v["human"], v[m]) for _, v in sorted(lookup.items())]
            if any(a["group"] != b["group"] for a, b in pairs):
                raise ValueError("Separated paired photos")
            yield m, [r for p in pairs for r in p]
            if m == "primary":
                for gen in sorted({b["system"] for a, b in pairs}):
                    yield gen, [r for p in pairs if p[1]["system"] == gen for r in p]
    elif family in SINGLES:
        subset = defaultdict(list)
        for r in rows:
            if (family == "synthbuster") == (r["role"] == "human"):
                raise ValueError("Wrong single-class role")
            subset[r["system"] if family == "synthbuster" else r["split"]].append(r)
        for k, v in sorted(subset.items()):
            yield k, v
    else:
        raise ValueError("Unknown collection")


def audit_population(rows, draws):
    """Evaluate one fixed population. Scores for 'joint' are always the original reader's."""
    y = [int(r["role"] != "human") for r in rows]
    groups = [r["group"] for r in rows]
    joint = []
    item = []
    deltas = []
    by_method = defaultdict(list)
    for view in sorted(rows[0]["scores"]):
        by_engine = {}
        for name in sorted(rows[0]["scores"][view]):
            probs, high, choices = zip(*(r["scores"][view][name] for r in rows))
            if len(set(high)) != 1:
                raise ValueError("Unexpected mixture of thresholds")
            by_engine[name] = choices
            if len(set(y)) == 2:
                stats, _ = review_metrics.assess(y, probs, groups, high[0], choices, draws)
                if name in ("lora", "ensemble"):
                    stats["bins"] = calibration_bins(y, probs)
            else:
                stats, _ = review_metrics.decisions(y, choices, groups, draws)
                stats.update(
                    n=len(y),
                    groups=len(set(groups)),
                    mean_probability=mean(probs),
                    **{"tpr" if y[0] else "fpr": mean(p > high[0] for p in probs)},
                )
            item.append(dict(view=view, engine=name, **stats))
            if view in views.STRESS:
                by_method[name].append(choices)
        for name in ("ensemble", *AUGMENTED):
            if name in by_engine:
                delta, _ = review_metrics.compare(y, by_engine[name], by_engine["lora"], groups, draws)
                deltas.append(dict(view=view, engine=name, **delta))
    for name, columns in sorted(by_method.items()):
        stats, _ = review_metrics.multiple(y, groups, columns, draws)
        joint.append(dict(engine=name, **stats))
    return dict(
        n=len(y),
        groups=len(set(groups)),
        real=y.count(0),
        synthetic=sum(y),
        by_history=item,
        across_histories=joint,
        issued_difference_vs_lora=deltas,
    )


def summary(family, draws=1000):
    full = fit.inputs(family)
    if family == "paired":
        verify_thresholds(full)
    rows = retained(full)
    z = lora(family, rows)
    for r in rows:
        r["scores"] = compute(family, r, z)
    result = dict(
        n=len(rows),
        near_fit=sum(r["near_fit"] for r in rows),
        models=dict(Counter(r["system"] for r in rows)),
        scores=[],
    )
    for name, pool in populations(family, rows):
        near = {r["case"] for r in pool if r["near_fit"]}
        for excluded in [False, True] if near else [False]:
            subset = [r for r in pool if not excluded or r["case"] not in near]
            if not subset:
                continue
            review = audit_population(subset, draws)
            result["scores"].append(dict(source=name, exclude_near=excluded, **review))
            for v in review["by_history"]:
                if v["engine"] in AUGMENTED and v["view"] in ("native", "half"):
                    print(
                        family,
                        name,
                        excluded,
                        v["view"],
                        v["engine"],
                        *(
                            round(v[k], 4) if v[k] is not None else "-"
                            for k in ("issued_fpr", "issued_tpr", "coverage")
                        ),
                        flush=True,
                    )
    save_json(FOLDER / f"{family}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("infer", "summary"))
    p.add_argument("families", nargs="*")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    a = p.parse_args()
    families = a.families or photo_inputs.FAMILIES
    if not set(families) <= set(photo_inputs.FAMILIES):
        p.error("Unexpected photo family")
    if a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, {family_key(k): TASK for k in families}, reader)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            for kind in families:
                summary(kind)
