"""Explain score gaps on matched service replies, keeping inference and the original study fixed."""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from math import fsum, isclose

import numpy as np

from . import service_inputs as src
from . import service_study, short_inputs, short_study, short_text
from .catalog import save_json
from .common import uid
from .evidence import calibrated
from .metrics import interval, weights

NAMES = ("reader", "length", "punctuation")
ORDERS = tuple(permutations(range(3)))
BASE = "native"
RESULT = src.RESULT / "trace.json"


def decompose(human, machine, curve):
    """Switch raw margin, explicit length and both punctuation flags in all six orders."""
    readings = (human, machine)
    scores = {}
    for mask in range(8):
        margin = readings[mask & 1]["margin"]
        n = readings[(mask >> 1) & 1]["desc"][0]
        marks = readings[mask >> 2]["desc"][1:]
        scores[mask] = calibrated(margin, short_text.parameters(curve, [n, *marks]))
    terms = [[] for _ in NAMES]
    for order in ORDERS:
        mask = 0
        for j in order:
            nxt = mask | (1 << j)
            terms[j].append(scores[nxt] - scores[mask])
            mask = nxt
    effects = {k: fsum(v) / len(v) for k, v in zip(NAMES, terms, strict=True)}
    delta = scores[7] - scores[0]
    if not isclose(fsum(effects.values()), delta, abs_tol=1e-12):
        raise ValueError("Components no longer sum to the score difference")
    raw = machine["margin"] - human["margin"]
    return dict(
        **effects,
        gap=delta,
        score_h=scores[0],
        score_m=scores[7],
        win=float(delta > 0) + 0.5 * (delta == 0),
        raw_win=float(raw > 0) + 0.5 * (raw == 0),
        reversed=float(raw * delta < 0),
        **{"abs_" + k: abs(t) for k, t in effects.items()},
    )


def contrasts(rows, draws):
    """Shared resampling for all columns, by employee. The equal-employee mean is a separate estimand."""
    if not rows:
        return dict(n=0, groups=0)
    groups, index = np.unique([k for k, _ in rows], return_inverse=True)
    labels = list(rows[0][1])
    if any(list(r) != labels for _, r in rows):
        raise ValueError("Inconsistent trace fields")
    x = np.array([list(v.values()) for _, v in rows], float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Nonfinite change")
    totals = np.zeros((len(groups), len(labels)))
    np.add.at(totals, index, x)
    n = np.bincount(index)
    staff = totals / n[:, None]
    out = dict(n=len(rows), groups=len(groups))
    by_row = []
    by_person = []
    if len(n) >= 20 and draws:
        for w in weights(len(n), draws, uid("service-trace", groups.tolist())):
            by_row.append((w @ totals) / (w @ n)[:, None])
            by_person.append(w @ staff / len(n))
    for key, point, samples in (("case", x, by_row), ("staff", staff, by_person)):
        means = dict(zip(labels, map(float, point.mean(axis=0)), strict=True))
        out[key] = dict(mean=means)
        if samples:
            out[key]["interval"] = dict(zip(labels, map(interval, np.vstack(samples).T), strict=True))
    return out


def comparison(rows, draws):
    report = contrasts(rows, draws)
    counts = Counter(r["win"] for _, r in rows)
    report["order"] = {label: counts[k] for k, label in [(0, "human"), (0.5, "tie"), (1, "machine")]}
    report["reversals"] = sum(int(r["reversed"]) for _, r in rows)
    return report


def measurements(records):
    scores = short_inputs.inputs(src.TAG, src.RESULT, src.signature())
    curve = short_study.config(src.D)["curve"]
    pairs = []
    for row in records:
        key = row["case"]
        sides = row["sides"]
        h = scores.pop((key, src.HUMAN))[BASE]
        trials = {}
        for which, reply in sides.items():
            if which == src.HUMAN:
                continue
            record = scores.pop((key, which))
            if reply["present"]:
                out = decompose(h, record[BASE], curve)
                for field, condition in (("score_h", src.HUMAN), ("score_m", which)):
                    if not isclose(out[field], sides[condition]["scores"][BASE][0], abs_tol=1e-12):
                        raise ValueError("Trace does not reconstruct the issued probability")
                trials[which] = out
            elif record:
                raise ValueError("Unexpected blank reply")
        pairs.append((row, trials))
    if scores:
        raise ValueError("Unknown inputs")
    return pairs


def study(pairs, draws):
    out = {}
    for partition in ("all", "strict"):
        kept = [(r, t) for r, t in pairs if r["strict"] or partition == "all"]
        results = {}
        for m in src.MODELS:
            baseline = src.key(m, src.REGULAR)
            for kind in src.kinds(m):
                key = src.key(m, kind)
                selected = [(r, t) for r, t in kept if key in t]
                both = [
                    (r["group"], t[key])
                    for r, t in selected
                    if r["sides"][src.HUMAN]["hit"] and r["sides"][key]["hit"]
                ]
                values = [(r["group"], t[key]) for r, t in selected]
                info = dict(readable=comparison(values, draws), numbers=comparison(both, draws))
                if baseline != key:
                    data = [(r["group"], t[baseline], t[key]) for r, t in selected if baseline in t]
                    info["paired"] = dict(
                        baseline=baseline,
                        before=contrasts([(g, a) for g, a, _ in data], draws),
                        after=contrasts([(g, b) for g, _, b in data], draws),
                        changes=contrasts([(g, {k: b[k] - a[k] for k in a}) for g, a, b in data], draws),
                    )
                results[key] = info
        out[partition] = results
    return dict(draws=draws, studies=out)


def main():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        report = study(measurements(service_study.subjects()), service_study.DRAWS)
        save_json(RESULT, report)
        for k, row in report["studies"]["all"].items():
            by_case = row["readable"]["case"]["mean"]
            print(k, {x: round(by_case[x], 4) for x in (*NAMES, "gap", "win", "raw_win")})


if __name__ == "__main__":
    main()
