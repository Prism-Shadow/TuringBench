"""Numerical reproducibility of the optional text calibration, separate from a model rerun."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path

import numpy
import scipy
from threadpoolctl import threadpool_limits

from . import short_inputs, short_study
from .catalog import matrix, save_json
from .short_text import VIEWS, mapping
from .writing import TEXT_DOMAINS


def compare(d):
    data = short_inputs.inputs(d)
    stored = short_study.config(d)
    rebuilt = short_study.build(d, matrix(d, ["cal"]), data)
    report = short_study.refit_gap(stored, rebuilt)
    records = {}
    for split in ("test", "external"):
        keys = {r["case"] for r in matrix(d, [split])}
        if not keys:
            continue
        n = tail = verdict = 0
        maximum = 0.0
        boundary = Counter()
        for (case, _), views in data.items():
            if case not in keys:
                continue
            for name in (*VIEWS, "equal"):
                q = views[name]
                estimates = []
                for cfg in (stored, rebuilt):
                    p, high, label, _ = short_study.evaluate("review", d, q, refit=cfg)
                    low = mapping(cfg, q["desc"])["low"]
                    estimates.append((p, (p < low, p > high), label))
                first, second = estimates
                n += 1
                maximum = max(maximum, abs(first[0] - second[0]))
                if first[1] != second[1]:
                    tail += 1
                    boundary[name] += 1
                verdict += int(first[2] != second[2])
        if n != len(keys) * 2 * (len(VIEWS) + 1):
            raise ValueError("Missing perturbations")
        records[split] = dict(
            n=n, raw_boundary=tail, changes=verdict, max_probability_change=maximum, by_view=dict(boundary)
        )
    return dict(refit=report, splits=records)


def run():
    with threadpool_limits(1):
        docs = {d: compare(d) for d in sorted(TEXT_DOMAINS)}
    entries = [v for r in docs.values() for v in r["splits"].values()]
    total = {k: sum(r[k] for r in entries) for k in ("n", "raw_boundary", "changes")}
    total["max_probability_change"] = max(r["max_probability_change"] for r in entries)
    return dict(
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        domains=docs,
        total=total,
        views=[*VIEWS, "equal"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result["total"]))
