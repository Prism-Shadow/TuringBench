"""Frozen paired readings and cross-writer markers on an out-of-sample Chinese archive."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from scipy.stats import beta

from . import period_sources, review_metrics, short_inputs, short_study
from . import writer_inputs as src
from . import writer_source as pages
from .catalog import load_json, save_json, sha256
from .common import read
from .metrics import interval, paired

H = src.HUMAN
DRAWS = 2000
EFFECTS = ("auc", "coverage", "brier", "issued_fpr", "issued_tpr", "model_as_human")
SUMMARY = src.RESULT / "summary.json"


def validate(row, k, item, views):
    units = item["units"]
    if units < 0 or item["characters"] < units or (k == H and not item["present"]):
        raise ValueError("Bad source material lengths")
    expected = {"native": units} if item["present"] else {}
    for m in src.MODELS:
        n = min(row["sides"][m]["units"], row["sides"][H]["units"], 48)
        if n and k in (m, H):
            expected["equal-" + m] = n
    if set(views) != set(expected) or any(v["desc"][0] != expected[name] for name, v in views.items()):
        raise ValueError("Wrong matched length or missing native judgement")
    if k != H:
        if (
            item["common"] < 0
            or item["common"] > min(row["sides"][H]["characters"], item["characters"])
            or (item["identical"] and not item["reference_present"])
        ):
            raise ValueError("Cannot reproduce reported overlap")
    if row["width"] >= 6:
        metric = item["matched"]
        if (
            metric["positions"] != row["width"] - 5
            or not 0 <= metric["shared"] <= metric["positions"]
            or set(metric) != {*src.MARKERS, "shared", "positions"}
        ):
            raise ValueError("Inconsistent cross-writer reuse")
    elif "matched" in item:
        raise ValueError("Too short for a six-unit comparison")


def subjects():
    spec = load_json(pages.META)
    receipt = load_json(src.ANSWERS)
    if (
        spec["version"] != pages.VERSION
        or spec["archive"] != pages.signed(period_sources.inventory())
        or receipt["selection"] != sha256(pages.META)
        or receipt["measurements"] != sha256(src.PUBLIC)
        or set(receipt["models"]) != set(src.MODELS)
    ):
        raise ValueError("Stale writer measurements")
    predictions = short_inputs.inputs(src.TAG, src.RESULT, src.signature())
    records = list(read(src.PUBLIC))
    if len(records) != len({r["group"] for r in records}) or len(records) != len(
        {r["case"] for r in records}
    ):
        raise ValueError("Expected independent parsed bylines")
    for r in records:
        if (
            r["domain"] not in pages.DOMAINS
            or r["archive"] not in pages.ARCHIVES
            or (r["archive"] == "wayback" and r["domain"] != "fiction")
            or not 2010 <= r["year"] <= int(r["asof"][:4]) < 2022
            or set(r["sides"]) != set(src.SIDES)
            or min(v["units"] for v in r["sides"].values()) != r["width"]
        ):
            raise ValueError("Changed source or incorrect publication year")
        for k, item in r["sides"].items():
            views = predictions.pop((r["case"], k))
            validate(r, k, item, views)
            item["scores"] = {
                view: short_study.evaluate("review", r["domain"], obj)[:3] for view, obj in views.items()
            }
    if predictions:
        raise ValueError("Unused writer predictions")
    for d in pages.DOMAINS:
        series = Counter(str(r["year"]) for r in records if r["domain"] == d)
        counts = spec["stats"][d]
        if (
            series != spec["years"][d]
            or Counter(r["archive"] for r in records if r["domain"] == d) != spec["by_archive"][d]
            or sum(series.values()) != counts["kept"]
            or sum(counts.values()) != 2 * counts["pages"]
        ):
            raise ValueError("Writer sample and selection flow differ")
    return records


def single(rows, side):
    items = [r["sides"][side] for r in rows]
    valid = [q for q in items if q["present"]]
    counts = Counter(q["scores"]["native"][2] for q in valid)
    n = len(valid)
    fp = counts["model"]
    result = dict(
        requests=len(items),
        missing=len(items) - n,
        n=n,
        decisions=counts,
        mean_chars=mean(q["characters"] for q in items),
        mean_units=mean(q["units"] for q in items),
    )
    if side == H:
        result["human_flag_interval"] = [
            float(beta.ppf(0.025, fp, n - fp + 1)) if fp else 0.0,
            float(beta.ppf(0.975, fp + 1, n - fp)) if fp < n else 1.0,
        ]
    else:
        result.update(
            clipped=sum(q["clipped"] for q in items),
            identical=sum(q["identical"] for q in valid),
            reference_present=sum(q["reference_present"] for q in valid),
            common24=sum(q["common"] >= 24 for q in valid),
            longest=max((q["common"] for q in valid), default=0),
        )
    return result


def assess(rows, model, view):
    scores = [r["sides"][k]["scores"][view] for r in rows for k in (H, model)]
    p, high, labels = zip(*scores, strict=True)
    groups = [r["group"] for r in rows for _ in (0, 1)]
    if len(set(high)) != 1:
        raise ValueError("Incompatible operating points")
    metrics, draws = review_metrics.assess([0, 1] * len(rows), p, groups, high[0], labels, DRAWS)
    metrics.update(by_human=Counter(labels[::2]), by_model=Counter(labels[1::2]))
    return metrics, draws


def score(rows, m):
    available = [r for r in rows if r["sides"][m]["present"]]
    matched = [r for r in available if "equal-" + m in r["sides"][m]["scores"]]
    if not available:
        return dict(pairs=0, matched=0)
    full = assess(available, m, "native")
    result = dict(pairs=len(available), matched=len(matched), native=full[0])
    if not matched:
        return result
    same = full if len(matched) == len(available) else assess(matched, m, "native")
    equal = assess(matched, m, "equal-" + m)
    result["equal"] = equal[0]
    result["mean_width"] = mean(min(48, r["sides"][m]["units"], r["sides"][H]["units"]) for r in matched)
    diff = {}
    for k in EFFECTS:
        diff[k] = dict(baseline=same[0][k], difference=equal[0][k] - same[0][k])
        if k in same[1] and k in equal[1]:
            diff[k]["interval"] = interval(equal[1][k] - same[1][k])
    result["change"] = diff
    return result


def markers(series, d):
    rows = [r for r in series if r["width"] >= 6]
    if not rows:
        return dict(pairs=0)
    result = dict(pairs=len(rows), mean_width=mean(r["width"] for r in rows))
    groups = [r["group"] for r in rows]
    reuse = {}
    for k in src.SIDES:
        obs = [r["sides"][k]["matched"] for r in rows]
        hits = sum(r["shared"] for r in obs)
        total = sum(r["positions"] for r in obs)
        reuse[k] = dict(
            shared=hits,
            total=total,
            rate=hits / total,
            with_repeat=sum(r["shared"] > 0 for r in obs),
            mean_rate=mean(r["shared"] / r["positions"] for r in obs),
        )
    result["reuse"] = reuse
    # Reuse shares a reference set. Report descriptive counts, no naive row bootstrap on that column.
    for key in src.MARKERS:
        values = {side: [r["sides"][side]["matched"][key] for r in rows] for side in src.SIDES}
        result[key] = {
            m: paired(groups, values[H], values[m], (src.TAG, d, key, m), draws=DRAWS, tests=False)
            for m in src.MODELS
        }
    return result


def uncapped(rows):
    keep = [
        r for r in rows if all(r["sides"][m]["present"] and not r["sides"][m]["clipped"] for m in src.MODELS)
    ]
    out = dict(n=len(keep), excluded=len(rows) - len(keep))
    if (
        len(keep) >= 10
        and min(sum("equal-" + m in r["sides"][m]["scores"] for r in keep) for m in src.MODELS) >= 10
    ):
        out.update(human=single(keep, H), comparisons={m: score(keep, m) for m in src.MODELS})
    return out


def summary():
    records = subjects()
    result = {}
    for d in pages.DOMAINS:
        rows = [r for r in records if r["domain"] == d]
        base = {k: single(rows, k) for k in src.SIDES}
        scores = {m: score(rows, m) for m in src.MODELS}
        checked = {}
        for archive in pages.ARCHIVES:
            selected = [r for r in rows if r["archive"] == archive]
            if selected and len(selected) < len(rows):
                checked[archive] = dict(
                    n=len(selected),
                    human=single(selected, H),
                    comparisons={m: score(selected, m) for m in src.MODELS},
                )
        result[d] = dict(
            pairs=len(rows),
            years=Counter(r["year"] for r in rows),
            sources=base,
            comparisons=scores,
            writing=markers(rows, d),
            by_archive=checked,
            uncapped=uncapped(rows),
        )
        print(
            d,
            len(rows),
            base[H]["decisions"],
            {k: round(r["native"]["auc"], 4) for k, r in scores.items() if r["pairs"]},
            flush=True,
        )
    save_json(
        SUMMARY,
        dict(
            inputs=src.signature(),
            reader=sha256(src.RESULT / (src.TAG + ".jsonl.gz")),
            draws=DRAWS,
            domains=result,
        ),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        summary()
