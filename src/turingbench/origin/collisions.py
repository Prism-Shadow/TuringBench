"""Finite-sample identifiability limits implied by exact input overlap."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import groupby

from . import evidence
from .catalog import ARTIFACTS, DOMAINS, RESULTS, load_json, matrix, save_json
from .common import uid


def envelope(pairs):
    """Enumerate empirical likelihood ratios; exact fractions keep tied levels together."""
    counts = defaultdict(lambda: [0, 0])
    for h, m in pairs:
        counts[h][0] += 1
        counts[m][1] += 1
    n = len(pairs)
    if not n:
        raise ValueError("No paired inputs")
    mixed = [(a, b) for a, b in counts.values() if a and b]
    floor = sum(min(a, b) for a, b in mixed)
    order = lambda pair: Fraction(pair[1], sum(pair))
    remaining = n
    correct_twice = 0
    hits = 0.0
    budget = n * 0.05
    for _, bins in groupby(sorted(counts.values(), key=order, reverse=True), key=order):
        h, m = map(sum, zip(*bins))
        remaining -= h
        correct_twice += m * (2 * remaining + h)
        hits += m * (min(1, max(0, budget / h)) if h else 1)
        budget -= h
    if remaining:
        raise ValueError("Class totals differ")
    return dict(
        pairs=n,
        unique=len(counts),
        equal_pairs=sum(a == b for a, b in pairs),
        mixed_inputs=len(mixed),
        human_shared=sum(a for a, _ in mixed),
        model_shared=sum(b for _, b in mixed),
        unavoidable_errors=floor,
        forced_accuracy_max=1 - floor / (2 * n),
        empirical_auc_max=correct_twice / (2 * n * n),
        tpr_max_at_five=hits / n,
    )


def study(d, with_predictions):
    from .predictions import replay

    ref = load_json(ARTIFACTS / "reference" / f"{d}.json")["reference"]
    scores = replay(d) if with_predictions else {}
    for part in ("test", "external"):
        samples = matrix(d, [part])
        if not samples:
            continue
        rows = defaultdict(list)
        seen = defaultdict(set)
        for v in samples:
            parts = defaultdict(list)
            for x in v["x"]:
                parts["measurements"].append(tuple(x))
                parts["bins"].append(tuple(i for _, i, _ in evidence.contributions(ref, x)))
                t = evidence.table(ref, x)
                key = (tuple(tuple(c) for c in t["cells"]), t["rest"])
                parts["table"].append(key)
                if with_predictions:
                    p = scores[uid(evidence.VERSION, d, x)]
                    seen[key].add((p["codes"], p["margin"]))
            for k, pair in parts.items():
                rows[k].append(pair)
        values = {k: envelope(pairs) for k, pairs in rows.items()}
        for k in ("forced_accuracy_max", "empirical_auc_max", "tpr_max_at_five"):
            x = [row[k] for row in values.values()]
            if any(a + 1e-12 < b for a, b in zip(x, x[1:])):
                raise ValueError(f"Non-monotone attainable {k}")
        if with_predictions:
            multi = [vals for vals in seen.values() if len(vals) > 1]
            values["numerical_variants"] = dict(
                groups=len(multi),
                max_range=max((max(z for _, z in v) - min(z for _, z in v) for v in multi), default=0.0),
                distinct_codes=sum(len({c for c, _ in v}) > 1 for v in multi),
            )
        yield dict(domain=d, split=part, **values)


def main(with_predictions):
    rows = [r for d in DOMAINS for r in study(d, with_predictions)]
    for r in sorted(rows, key=lambda r: r["table"]["forced_accuracy_max"]):
        t = r["table"]
        print(
            r["domain"],
            r["split"],
            t["pairs"],
            t["equal_pairs"],
            t["unavoidable_errors"],
            round(t["forced_accuracy_max"], 3),
            flush=True,
        )
    if with_predictions:
        save_json(RESULTS / "collisions.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-count", action="store_true")
    main(not parser.parse_args().only_count)
