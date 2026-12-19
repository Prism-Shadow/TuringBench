"""Did abnormal distance to both populations track the generation cap or specific presentation features?"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import budget, writing
from . import transfer_review as transfer
from . import typical_fit as fit
from . import typicality as t
from .catalog import save_json, schema, sha256, vector
from .common import read, write

PROBES = t.OUT / "limit-measurements.jsonl.gz"
SUMMARY = t.OUT / "limits.json"
FIELDS = ("all", "ending", "markup")
TARGET = "d2l-zh"
DOMAIN = transfer.SETTINGS[TARGET]
MODEL = "ministral14"


def observations():
    index = {(r["source"], r["case"]): r for r in read(budget.SNAPSHOT)}
    for name in budget.MODELS:
        tasks = budget.selected(name)
        responses = budget.saved(name, tasks)
        for c, q in sorted(responses.items()):
            original = tasks[c][0]
            expected = index.pop((name, c))
            cols = schema(expected["domain"])["columns"]
            if any(original[k] != expected[k] for k in ("lang", "domain", "group", "split")):
                raise ValueError("Mismatched task")
            sides = {}
            for k in budget.LABELS:
                raw = q["content"][k]
                props = budget.response(raw["text"], expected["lang"])
                if not props["readable"] or expected[k] != {
                    **props,
                    **{f: raw[f] for f in ("limit", "clipped", "tokens")},
                }:
                    raise ValueError("Changed duration control")
                sides[k] = vector(cols, writing.features(raw["text"]))
            yield dict(case=c, source=name, x=sides)
    if index:
        raise ValueError("Missing budget evidence")


@lru_cache(maxsize=16)
def variants(d):
    main = t.reference("main", d)
    _, _, sample, _ = fit.partitions(fit.records("main", d))
    cal = np.asarray([r["x"] for r in sample], dtype=float)
    if len(cal) != main["cal_groups"]:
        raise ValueError("Changed calibration membership")
    result = {"all": main}
    for key in FIELDS[1:]:
        j = main["columns"].index(key)
        active = t.split(main)
        if j not in active:
            result[key] = main
            continue
        skip = active.index(j)
        keep = [i for i in range(len(active)) if i != skip]
        p = np.asarray(main["precision"])
        reduced = p[np.ix_(keep, keep)] - np.outer(p[keep, skip], p[skip, keep]) / p[skip, skip]
        mod = dict(main, precision=reduced.tolist(), scaling=main["scaling"].copy())
        mod["scaling"][j] = 0
        z = fit.transform(cal, mod)
        for side, name in enumerate(t.SIDES):
            mod[name] = dict(center=[main[name]["center"][i] for i in keep])
            mod[name]["bank"] = sorted(fit.squared(z[:, side], mod, name).tolist())
        result[key] = mod
    return result


def table(d, x):
    if x.shape[-1] != len(schema(d)["columns"]):
        raise ValueError("Wrong measurement vector")
    return {k: fit.ranks(x, v).max(axis=-1) <= t.CUTOFF for k, v in variants(d).items()}


def original():
    rows = list(transfer.rows(TARGET))
    cases = {r["case"]: r for r in read(t.OUT / "diagnostics.jsonl.gz") if r["panel"] == TARGET}
    out = {}
    for name in ("human", *budget.MODELS):
        x = np.asarray([r["views"]["native"][name] for r in rows])
        a = table(DOMAIN, x)
        valid = [r for r, flag in zip(x, a["all"], strict=True) if flag]
        diagnostics = [t.report("main", DOMAIN, r) for r in valid]
        if not all(q["state"] == "far" for q in diagnostics):
            raise ValueError("Single and batched checks disagree")
        for r, flag in zip(rows, a["all"], strict=True):
            source = cases[r["case"]]["sources"][name]
            if (max(source["human_rank"], source["model_rank"]) <= t.CUTOFF) != flag:
                raise ValueError("Distance differs from published probe")
        out[name] = dict(
            n=len(x),
            far={k: int(v.sum()) for k, v in a.items()},
            without_end=int((x[:, schema(DOMAIN)["columns"].index("ending")] == 0).sum()),
            largest={k: dict(Counter(r[k]["field"] for r in diagnostics)) for k in t.SIDES},
        )
    return out


def aggregate(rows):
    result = {}
    for k in FIELDS:
        c = Counter((int(r[k][0]), int(r[k][1])) for r in rows)
        result[k] = dict(
            repeat=c[1, 1] + c[1, 0],
            relaxed=c[1, 1] + c[0, 1],
            both=c[1, 1],
            neither=c[0, 0],
            repeat_only=c[1, 0],
            relaxed_only=c[0, 1],
        )
    return dict(n=len(rows), groups=len({r["group"] for r in rows}), comparisons=result)


def summary():
    index = {(r["source"], r["case"]): r for r in read(budget.SNAPSHOT)}
    panels = defaultdict(list)
    for q in read(PROBES):
        orig = index.pop((q["source"], q["case"]))
        d = orig["domain"]
        cols = schema(d)["columns"]
        for tag in budget.LABELS:
            x = q["x"][tag]
            if x[cols.index("units")] != orig[tag]["units"] or x[cols.index("ending")] != orig[tag]["end"]:
                raise ValueError("Mismatch to original ending or length")
        panel = tuple(orig[k] for k in ("source", "archive", "domain", "split"))
        panels[panel].append((orig["group"], [q["x"][k] for k in budget.LABELS]))
    if index:
        raise ValueError("Missing counterfactual sample")
    all_rows = []
    results = []
    for (source, archive, d, split), data in sorted(panels.items()):
        a = table(d, np.array([x for g, x in data]))
        z = [dict(group=g, **{k: v[i] for k, v in a.items()}) for i, (g, x) in enumerate(data)]
        results.append(dict(domain=d, archive=archive, source=source, split=split, **aggregate(z)))
        all_rows.extend(z)
    data = original()
    print(data[MODEL], flush=True)
    print(aggregate(all_rows), flush=True)
    save_json(
        SUMMARY,
        dict(
            snapshot=sha256(budget.SNAPSHOT),
            measurements=sha256(PROBES),
            original=data,
            pooled=aggregate(all_rows),
            panels=results,
        ),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect", "summary"])
    with threadpool_limits(1):
        if p.parse_args().stage == "collect":
            write(PROBES, observations())
        else:
            summary()
