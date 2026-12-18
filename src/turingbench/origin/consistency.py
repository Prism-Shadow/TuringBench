"""Exploratory conjunction across four answer sets on the same test problems.

One vote per non-tied group and generator. The inference targets the conditional
direction frequency. Magnitudes and sensitivity to capped completions are descriptive.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from statistics import fmean

from .catalog import RESULTS, domain_table, matrix, save_json, schema
from .challenge_eval import ANSWERERS, DOMAINS, MODELS, records

DESCRIPTIVE = {"answer_sim", "retrieval", "specificity"}
TIE = 1e-6
MIN_GROUPS = 20
DIRECTIONS = (1, -1)


def tail(count, other):
    """Upper tail of Binomial(count + other, 1/2), including count."""
    n = count + other
    if n < MIN_GROUPS:
        return 1.0
    # For small p, sum the short tail directly. Avoid subtractive cancellation.
    if count > other:
        num = sum(math.comb(n, i) for i in range(other + 1))
    else:
        num = (1 << n) - sum(math.comb(n, i) for i in range(count))
    return max(math.nextafter(0.0, 1.0), num / (1 << n))


def holm(p):
    """Return adjusted values in original order, keeping p=1 slots."""
    if any(not 0 <= v <= 1 for v in p):
        raise ValueError("Invalid p value")
    corrected = [1.0] * len(p)
    high = 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        high = min(1.0, max(high, p[i] * (len(p) - rank)))
        corrected[i] = high
    return corrected


def describe(samples):
    groups = defaultdict(list)
    for group, human, answer in samples:
        if not (math.isfinite(human) and math.isfinite(answer)):
            raise ValueError("Non-finite outcome")
        groups[group].append(answer - human)
    diffs = [fmean(d) for d in groups.values()]
    up = sum(d > TIE for d in diffs)
    down = sum(d < -TIE for d in diffs)
    return dict(
        pairs=len(samples),
        groups=len(groups),
        up=up,
        down=down,
        ties=len(diffs) - up - down,
        human=fmean(x[1] for x in samples) if samples else None,
        answer=fmean(x[2] for x in samples) if samples else None,
        gap=fmean(b - a for _, a, b in samples) if samples else None,
        group_gap=fmean(diffs) if groups else None,
    )


def concordant(parts):
    if len(parts) != len(ANSWERERS):
        raise ValueError("All generator comparisons required")
    for sign in DIRECTIONS:
        if all(v[x] is not None and v[x] * sign > TIE for v in parts for x in ("gap", "group_gap")):
            return sign
    return 0


def test_direction(parts):
    if len(parts) != len(ANSWERERS):
        raise ValueError("Missing answer set")
    up = max(v["p_up"] for v in parts)
    down = max(v["p_down"] for v in parts)
    return min(1.0, 2 * min(up, down)), (up < down) - (down < up)


def joint_items(r):
    outcomes = {m: dict(r["checks"][m]) for m in ANSWERERS}
    if "repeated" in r:
        for m in ANSWERERS:
            outcomes[m]["bank"] = r["repeated"]["human"], r["repeated"][m]
    for key in sorted(set.intersection(*(set(v) for v in outcomes.values())) - {"reuse"}):
        values = {m: v[key] for m, v in outcomes.items()}
        refs = [a for a, b in values.values()]
        if max(refs) - min(refs) > 3e-7 + 1e-14:
            raise ValueError("Human reference differs by generator")
        yield key, values


def collect(d, *, omit=frozenset()):
    original = {r["case"]: r.get("audit", {}) for r in matrix(d, {"test"})}
    samples = defaultdict(list)
    n = uncapped = 0
    for r in records(d):
        if r["split"] != "test":
            continue
        audit = original.pop(r["case"])
        if r["case"] in omit:
            continue
        primary = (
            None if d in {"open-qa", "abstract"} else audit["clipped" if d == "python" else "ai_clipped"]
        )
        keep = not (primary or any(r["audit"][m]["clipped"] for m in MODELS))
        n += 1
        uncapped += int(keep)
        for key, values in joint_items(r):
            samples[key].append((r["group"], keep, values))
    if original or (not n and not omit):
        raise ValueError("Unmatched test problems")
    sizes = dict(test=n, retained=uncapped, unknown_primary_cap=d in {"open-qa", "abstract"})
    return sizes, samples


def compare(samples, key):
    parts, retained = [], []
    for m in ANSWERERS:
        full = describe([(g, *v[m]) for g, _, v in samples])
        sub = describe([(g, *v[m]) for g, keep, v in samples if keep])
        for a, b in (("up", "down"), ("down", "up")):
            full["p_" + a] = 1.0 if key in DESCRIPTIVE else tail(full[a], full[b])
        parts.append(dict(model=m, **full, **{"retained_" + k: v for k, v in sub.items()}))
        retained.append(sub)
    p, direction = test_direction(parts)
    return dict(p=p, direction=direction, means=concordant(parts), retained_means=concordant(retained)), parts


def summary():
    sizes, cells, entries = {}, [], []
    table = domain_table()
    for d in DOMAINS:
        sizes[d], samples = collect(d)
        names = {**schema(d)["checks"], "bank": "扣除提示窗口后在留出半组短语库中的复用率"}
        for key, measures in sorted(samples.items()):
            shared, parts = compare(measures, key)
            cells.append(dict(domain=d, label=table[d]["label"], key=key, measure=names[key], **shared))
            entries.append(parts)
    if len(cells) != 131:
        raise ValueError("Unexpected test family")
    adjusted = holm([r["p"] for r in cells])
    rows = []
    for cell, parts, p in zip(cells, entries, adjusted, strict=True):
        cell["p_holm"] = p
        cell["supported"] = p < 0.05 and cell["direction"] == cell["means"] != 0
        cell["persists"] = cell["supported"] and cell["retained_means"] == cell["direction"]
        rows.extend({**cell, **r} for r in parts)
    with (RESULTS / "consistency.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        sizes=sizes,
        endpoints=len(cells),
        descriptive=sum(c["key"] in DESCRIPTIVE for c in cells),
        aligned=sum(bool(c["means"]) for c in cells),
        holm=sum(p < 0.05 for p in adjusted),
        supported=sum(c["supported"] for c in cells),
        persists=sum(c["persists"] for c in cells),
    )
    save_json(RESULTS / "consistency.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    summary()
