"""Paired attribute coverage, matched color interventions and cross-category reuse on unseen products."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import numpy as np

from . import briefs
from . import catalogue_inputs as src
from .catalog import RESULTS, load_json, save_json, sha256
from .common import RELEASE, read
from .metrics import paired

OUT = RESULTS / "catalogue.json"


def inputs():
    meta = load_json(src.INFO)
    spec = load_json(src.RECEIPT)
    source = next(
        r for r in read(RELEASE / "sources" / "files.jsonl.gz") if r["name"] == src.zh_history.AD.name
    )
    if (
        meta["source"] != source["sha256"]
        or meta["archive"] != sha256(src.zh_history.ADS)
        or spec["version"] != src.VERSION
        or meta["version"] != src.VERSION
        or spec["selection"] != sha256(src.INFO)
        or spec["measurements"] != sha256(src.RESULTS)
        or spec["overlap"] != sha256(src.EDGES)
        or spec["sources"] != list(src.SIDES)
        or set(spec["outputs"]) != set(src.MODELS)
    ):
        raise ValueError("Inconsistent publication")
    rows = list(read(src.RESULTS))
    stats = meta["stats"]
    if (
        len(rows) != stats["study"]
        or len({r["case"] for r in rows}) != len(rows)
        or Counter(r["category"] for r in rows) != stats["categories"]
        or sum(r["equal"] for r in rows) != stats["identical"]
        or sum("color" in r["original"] for r in rows) != stats["changed"]
        or spec["unique"] != 2 * len(rows) - stats["identical"] + stats["changed"]
    ):
        raise ValueError("Inconsistent selection")
    for r in rows:
        changed = "color" in r["original"]
        if set(r["models"]) != set(src.MODELS) or r["year"] != 2019 or set(r["counts"]) != set(src.SETS):
            raise ValueError("Incomplete or undated product")
        arms = src.ARMS if changed else src.ARMS[:2]
        for block in r["models"].values():
            if set(block) != set(arms) or (r["equal"] and block["early"] != block["aligned"]):
                raise ValueError("Unexpected generation arms")
        for v in [r["original"], *(t for block in r["models"].values() for t in block.values())]:
            if ("color" in v) != changed or any(
                not 0 <= v["lead"][k] <= v["full"][k] <= n for k, n in r["counts"].items()
            ):
                raise ValueError("Impossible word counts")
    return spec, rows


def overlap(rows, edges, included, tag, draws):
    a = np.asarray([e[:2] for e in edges], int)
    hits = np.asarray([e[2] for e in edges], int)
    if (
        len(np.unique(a, axis=0)) != len(edges)
        or a.min() < 0
        or a.max() >= len(rows)
        or np.any(a[:, 0] >= a[:, 1])
        or any(rows[i]["category"] == rows[j]["category"] for i, j in a)
    ):
        raise ValueError("Product pair mismatch")
    sizes = np.asarray([r["sizes"] for r in rows], int)
    if sizes[a].min() < 10 or (hits < 0).any():
        raise ValueError("Filtered windows expected")
    keep = included[a].all(axis=1)
    i, j = a[keep].T
    total = sizes[i] * sizes[j]
    if (hits[keep] > total).any():
        raise ValueError("Invalid overlap count")
    data = dict(per_million=1e6 * hits[keep] / total, any_match=hits[keep] > 0)
    weights = briefs.multipliers(len(rows), included, draws, ("catalogue", tag))
    return briefs.measure(a, weights, keep, data, sources=src.SIDES)


def probe(rows, model, k, view, draws):
    keep = [r for r in rows if r["counts"][k] > 0]
    if not keep:
        return None

    def rate(r, item):
        return item[view][k] / r["counts"][k]

    hist = [rate(r, r["original"]) for r in keep]
    a = [rate(r, r["models"][model]["early"]) for r in keep]
    b = [rate(r, r["models"][model]["aligned"]) for r in keep]
    cases = [r["case"] for r in keep]
    stats = dict(
        n=len(keep), words=sum(r["counts"][k] for r in keep), hist=mean(hist), early=mean(a), aligned=mean(b)
    )
    # Same draws for all contrasts on the same rows. Every case is a single distinct product.
    for key, u, v in (
        ("early_minus_hist", hist, a),
        ("aligned_minus_hist", hist, b),
        ("aligned_minus_early", a, b),
    ):
        x = paired(cases, u, v, ("catalogue", k, cases), draws=draws, tests=False)
        stats[key] = dict(delta=x["diff"], interval=x.get("interval"))
    return stats


def color_case(item):
    old, new = item["color"]
    return ("both" if new else "old") if old else ("new" if new else "neither")


def colors(rows, model, draws):
    keep = [r for r in rows if "color" in r["original"]]

    def values(arm):
        return [color_case(r["original"] if arm == "original" else r["models"][model][arm]) for r in keep]

    old = values("early")
    new = values("changed")
    delta = paired(
        [r["case"] for r in keep],
        [v == "new" for v in old],
        [v == "new" for v in new],
        "catalogue-color",
        draws=draws,
        tests=False,
    )
    return dict(
        n=len(keep),
        historical=dict(Counter(values("original"))),
        early=dict(Counter(old)),
        changed=dict(Counter(new)),
        transitions=dict(Counter(x + "_to_" + y for x, y in zip(old, new, strict=True))),
        new_only_change=dict(delta=delta["diff"], interval=delta.get("interval")),
    )


def diagnostics(rows, model):
    out = {}
    for arm in src.ARMS:
        answers = [r["models"][model][arm] for r in rows if arm in r["models"][model]]
        out[arm] = dict(
            n=len(answers),
            clipped=sum(v["clipped"] for v in answers),
            missing=sum(not v["present"] for v in answers),
            units=mean(v["units"] for v in answers),
        )
    return out


def summary(draws):
    spec, rows = inputs()
    edges = list(read(src.EDGES))
    out = dict(draws=draws, receipt=sha256(src.RECEIPT), unique=spec["unique"])
    for tag in ("all", "uncapped"):
        keep = np.array(
            [tag == "all" or not any(r["models"][m]["early"]["clipped"] for m in src.MODELS) for r in rows]
        )
        out[tag] = overlap(rows, edges, keep, tag, draws)
    out["models"] = {
        m: dict(
            color=colors(rows, m, draws),
            diagnostics=diagnostics(rows, m),
            measures={
                view: {k: probe(rows, m, k, view, draws) for k in src.SETS} for view in ("full", "lead")
            },
        )
        for m in src.MODELS
    }
    save_json(OUT, out)


if __name__ == "__main__":
    summary(briefs.DRAWS)
