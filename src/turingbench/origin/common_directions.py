"""Require the same conditional direction across dates, generators and cap exclusions.

This is a reanalysis of archived measurements. Repeated conditions are restrictions,
not independent samples. Fixed reference corpora are never redefined.
"""

from __future__ import annotations

import csv
import math

from . import consistency as c
from . import period
from .catalog import RESULTS, load_json, save_json, sha256

VERSIONS = ("all", "archive", "archive-plus")
SCOPES = ("full", "retained")
SOURCE = RESULTS / "consistency.csv"
HISTORY = RESULTS / "period" / "outcome-checks.csv"
DEST = RESULTS / "period"


def lookup(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[k] for k in columns): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate comparison")
    return index


def verify(row, original):
    prefix = "" if row["scope"] == "full" else "retained_"
    for k in ("pairs", "groups", "up", "down", "ties", "human", "answer", "gap", "group_gap"):
        saved = original[prefix + k]
        if row[k] is None:
            match = not saved
        elif isinstance(row[k], int):
            match = saved == str(row[k])
        else:
            match = bool(saved) and math.isclose(float(saved), row[k], abs_tol=1e-12, rel_tol=0)
        if not match:
            raise ValueError(f"Original four-generator check changed: {k}")


def evaluate(key, samples):
    rows = []
    for version in VERSIONS:
        for scope in SCOPES:
            for model in c.ANSWERERS:
                summary = c.describe(
                    [(g, *v[model]) for g, keep, v in samples[version] if scope == "full" or keep]
                )
                for a, b in (("up", "down"), ("down", "up")):
                    summary["p_" + a] = 1.0 if key in c.DESCRIPTIVE else c.tail(summary[a], summary[b])
                rows.append(dict(version=version, scope=scope, model=model, **summary))
    means = 0
    for sign in c.DIRECTIONS:
        if all(row[k] is not None and sign * row[k] > c.TIE for row in rows for k in ("gap", "group_gap")):
            means = sign
    up = max(row["p_up"] for row in rows)
    down = max(row["p_down"] for row in rows)
    return dict(means=means, direction=(up < down) - (up > down), p=min(1.0, 2 * min(up, down))), rows


def write(name, rows):
    with (DEST / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary():
    original = lookup(SOURCE, ("domain", "key", "model"))
    history = lookup(HISTORY, ("domain", "key"))
    expected_sizes = load_json(RESULTS / "consistency.json")["sizes"]
    expected_dates = load_json(DEST / "outcome-checks.json")["domains"]
    omit = {v: period.excluded(v) for v in VERSIONS}
    if omit["all"] or not omit["archive-plus"] <= omit["archive"]:
        raise ValueError("Non-nested evidence")
    results, cells, sizes = [], [], {}
    for d in c.DOMAINS:
        sizes[d] = {}
        samples = {}
        for version in VERSIONS:
            sizes[d][version], samples[version] = c.collect(d, omit=omit[version])
            if sizes[d][version]["test"] != expected_dates[d]["samples"][version]["test"]:
                raise ValueError(f"Unmatched historical denominator: {d} {version}")
        if sizes[d]["all"] != expected_sizes[d]:
            raise ValueError("Original size changed")
        for key in sorted(samples["all"]):
            first = original[d, key, c.ANSWERERS[0]]
            target = dict(domain=d, label=first["label"], key=key, measure=first["measure"])
            prior = history.get((d, key))
            if (prior is None) != (key == "bank") or (prior and first["measure"] != prior["measure"]):
                raise ValueError("Compared incompatible endpoints")
            stats, rows = evaluate(key, {v: samples[v].get(key, []) for v in VERSIONS})
            for row in rows:
                if row["version"] == "all":
                    verify(row, original[d, key, row["model"]])
                cells.append({**target, **row})
            for model in c.ANSWERERS:
                original.pop((d, key, model))
            results.append(
                dict(
                    **target,
                    **stats,
                    original_supported=int(first["supported"] == "True"),
                    original_persists=int(first["persists"] == "True"),
                    historical=int(prior["conservative"]) if prior else None,
                )
            )
    if original or len(results) != 131 or len(cells) != 24 * len(results):
        raise ValueError("Missing comparisons")
    for row, adj in zip(results, c.holm([r["p"] for r in results]), strict=True):
        row["holm"] = adj
        row["supported"] = int(adj < 0.05 and row["direction"] == row["means"] != 0)
        if row["supported"] and not row["original_persists"]:
            raise ValueError("Added constraints cannot create support")
    report = dict(
        endpoints=len(results),
        cells=len(cells),
        descriptive=sum(r["key"] in c.DESCRIPTIVE for r in results),
        aligned=sum(bool(r["means"]) for r in results),
        supported=sum(r["supported"] for r in results),
        historical_overlap=sum(r["supported"] and r["historical"] == 1 for r in results),
    )
    write("common-directions.csv", results)
    write("common-cells.csv", cells)
    save_json(
        DEST / "common-directions.json",
        dict(**report, sizes=sizes, original=sha256(SOURCE), history=sha256(HISTORY)),
    )
    print(report, flush=True)


if __name__ == "__main__":
    summary()
