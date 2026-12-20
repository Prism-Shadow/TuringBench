"""Paired endpoint sensitivity with a two-order decomposition of changes in probability."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import ending_inputs as source
from . import short_inputs, short_study, short_text
from .catalog import save_json, sha256
from .common import uid
from .ending_check import decompose
from .metrics import interval, roc, weights

SUMMARY = source.CACHE / "summary.json"
DECISIONS = ("model", "human", "uncertain")
DRAWS = 1000


def measured(domain, units, bare, stop):
    if (
        bare["desc"][0] != units
        or stop["desc"] != [units, 0, 0]
        or bare["desc"][2] != 1
        or type(bare["same_input"]) is not bool
    ):
        raise ValueError("Word counts or final punctuation differ from plan")
    if bare["same_input"] and (
        not bare["clipped"]
        or any(bare[k] != stop[k] for k in ("margin", "parts", "codes", "removed", "clipped"))
    ):
        raise ValueError("Identical prompts received different scores")
    cfg = short_study.config(domain)
    original, modified, reader, calibration = decompose(
        bare["margin"],
        stop["margin"],
        short_text.mapping(cfg, bare["desc"]),
        short_text.mapping(cfg, stop["desc"]),
    )
    verdicts = []
    for q, p in [(bare, original), (stop, modified)]:
        probability, _, decision, _ = short_study.evaluate("review", domain, q)
        if p != probability or decision not in DECISIONS:
            raise ValueError("Changed reader probability or policy")
        verdicts.append(decision)
    a, b = verdicts
    row = dict(
        bare=original,
        stop=modified,
        change=modified - original,
        absolute=abs(modified - original),
        change_over_10pp=abs(modified - original) >= 0.1,
        reader=reader,
        calibration=calibration,
        abs_reader=abs(reader),
        abs_calibration=abs(calibration),
        identical_input=bare["same_input"],
        same_margin=bare["margin"] == stop["margin"],
        clipped_bare=bare["clipped"],
        clipped_stop=stop["clipped"],
        no_other_mark=bool(bare["desc"][1]),
        changed=a != b,
        opposite={a, b} == {"model", "human"},
        same_input_changed=bare["same_input"] and a != b,
        # Exploratory sensitivity after inspecting the primary results. No threshold is refit.
        both_decisive=a == b and a != "uncertain",
        both_human=a == b == "human",
        both_model=a == b == "model",
        gain_model=a != "model" and b == "model",
        lose_model=a == "model" and b != "model",
    )
    for outcome in DECISIONS:
        row["bare_" + outcome] = a == outcome
        row["stop_" + outcome] = b == outcome
        row["delta_" + outcome] = int(b == outcome) - int(a == outcome)
    return row, a + "_" + b


def records(panel):
    points = short_inputs.inputs(source.label(panel), source.CACHE, source.metadata(panel))
    refs = source.extended() if panel == source.REPLAY else source.primary(panel)
    for r in refs:
        if not r["units"]:
            yield r, None
            continue
        obs = points.pop((r["case"], r["source"]))
        if set(obs) != {k + "_" + v for k in source.PAIRS for v in source.VIEWS}:
            raise ValueError("Missing reading")
        sides = {}
        for k in source.PAIRS:
            sides[k] = measured(r["domain"], r["units"], *(obs[k + "_" + v] for v in source.VIEWS))
        yield r, sides
    if points:
        raise ValueError("Unexpected observations")


def means(data, groups, domains=None, draws=DRAWS):
    """Use common multiplicities for source groups shared by different domains."""
    names = tuple(data[0])
    if any(tuple(r) != names for r in data):
        raise ValueError("Mismatched fields")
    values = np.asarray([list(r.values()) for r in data], float)
    labels, index = np.unique(groups, return_inverse=True)
    g = len(labels)
    scope = domains if domains is not None else ["all"] * len(groups)
    levels, idx = np.unique(scope, return_inverse=True)
    d = len(levels)
    if len(labels) < 1 or len(values) != len(groups) or not np.isfinite(values).all():
        raise ValueError("Invalid observations")
    totals = np.zeros((g, d, len(names) + 1), dtype=float)
    np.add.at(totals, (index, idx), np.column_stack([values, np.ones(len(values))]))

    def average(z):
        parts = z.reshape(-1, d, len(names) + 1)
        ok = np.all(parts[:, :, -1] > 0, axis=1)
        return (parts[ok, :, :-1] / parts[ok, :, -1:]).mean(axis=1)

    point = average(totals.sum(axis=0))[0]
    result = dict(values=dict(zip(names, map(float, point), strict=True)))
    if g >= 2 and draws:
        line = totals.reshape(g, -1)
        boot = np.concatenate([average(w @ line) for w in weights(g, draws, uid("ending", labels.tolist()))])
        result.update(draws=len(boot), interval={k: interval(t) for k, t in zip(names, boot.T, strict=True)})
    return result


def describe(population, macro=False, draws=DRAWS):
    rows = [(r, v) for r, v in population if v is not None]
    if not rows:
        return dict(selected=len(population), pairs=0)
    groups = [r["group"] for r, v in rows]
    domains = [r["domain"] for r, v in rows]
    result = dict(
        selected=len(population), pairs=len(rows), groups=len(set(groups)), domains=len(set(domains))
    )
    for side in source.PAIRS:
        measured = [v[side][0] for r, v in rows]
        result[side] = means(measured, groups, domains if macro else None, draws)
        if not macro:
            result[side]["decisions"] = dict(Counter(v[side][1] for r, v in rows))
            result[side]["unchanged_inputs"] = sum(t["identical_input"] for t in measured)
    if len(set(domains)) == 1:
        labels = np.array([0, 1] * len(rows))
        result["auc"] = {
            tag: roc(labels, np.array([v[side][0][tag] for r, v in rows for side in source.PAIRS]))
            for tag in source.VIEWS
        }
    return result


def summary():
    primary = []
    domains = {}
    for panel in source.PANELS:
        if panel == source.REPLAY:
            continue
        data = list(records(panel))
        if len(data) != len({r["case"] for r, v in data}):
            raise ValueError("Duplicate cases")
        primary.extend(data)
        domains[panel] = describe(data)
        print(panel, domains[panel]["pairs"], domains[panel].get("auc"), flush=True)
    groups = defaultdict(list)
    for r, v in records(source.REPLAY):
        groups[r["archive"], r["source"], r["domain"], r["split"]].append((r, v))
    repeated = [
        dict(archive=a, source=s, domain=d, split=part, **describe(pop))
        for (a, s, d, part), pop in sorted(groups.items())
    ]
    pooled = describe(primary)
    macro = describe(primary, True)
    macro["auc"] = {k: float(np.mean([d["auc"][k] for d in domains.values()])) for k in source.VIEWS}
    sources = {p: sha256(source.CACHE / (source.label(p) + ".json")) for p in source.PANELS}
    save_json(
        SUMMARY, dict(sources=sources, by_domain=domains, pooled=pooled, macro=macro, extended=repeated)
    )
    for k in source.PAIRS:
        print(k, pooled[k]["decisions"], "mean absolute change", macro[k]["values"]["absolute"], flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        summary()
