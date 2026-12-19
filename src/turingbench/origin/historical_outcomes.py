"""Test the sensitivity of each original outcome to historical evidence and single groups."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from . import anchor_review, compare, metrics, period
from .catalog import CORE, DOMAINS, RESULTS, domain_table, load_json, save_json, schema, sha256

OUT = RESULTS / "period"
BASELINE = RESULTS / "outcomes.csv"
EDITS = ("all", "archive", "archive-plus")
SENSITIVITY = OUT / "outcome-checks.csv"
SUMMARY = OUT / "outcome-checks.json"
TOLERANCE = 1e-12
DRAWS = 2000
LEVEL = 0.05


def sign(x):
    return int(x > TOLERANCE) - int(x < -TOLERANCE)


def holm(probabilities):
    """Step-down adjusted p-values in input order. No independence between editions is required."""
    n = len(probabilities)
    result = [1.0] * n
    high = 0.0
    for j, idx in enumerate(sorted(range(n), key=probabilities.__getitem__)):
        p = probabilities[idx]
        if not 0 <= p <= 1:
            raise ValueError("Invalid test")
        high = max(high, min(1.0, (n - j) * p))
        result[idx] = high
    return result


def leave_one_out(triples):
    """Calculate influence without bootstrapping or re-testing every deleted group."""
    groups = defaultdict(list)
    for group, human, ai in triples:
        groups[group].append(ai - human)
    if len(groups) < 2:
        return None
    n = len(triples)
    totals = [math.fsum(values) for values in groups.values()]
    total = math.fsum(totals)
    remaining = [
        (total - signed) / (n - len(members)) for signed, members in zip(totals, groups.values(), strict=True)
    ]
    return min(remaining), max(remaining)


def direction(row):
    if row["n"] and row["groups"] >= 2:
        return sign(row["diff"])
    return 0


def stable(row, limits, expected):
    return bool(
        expected
        and direction(row) == expected
        and sign(row["group_mean"]) == expected
        and limits is not None
        and all(sign(value) == expected for value in limits)
    )


def band_supports(row, expected):
    ci = row.get("interval")
    return bool(expected and ci and all(sign(v) == expected for v in ci))


def measure(d, name, triples):
    row = dict(
        domain=d, key=name, measure=schema(d)["checks"][name], split="test", model="primary", lang="all"
    )
    if not triples:
        return dict(row, n=0, groups=0), None
    seed = (d, "test", "primary", "all", name)
    contrast = metrics.paired(*zip(*triples), seed, draws=DRAWS, tests=True)
    return dict(row, **contrast), leave_one_out(triples)


def denominators(version, d, rows, grp):
    distribution = Counter(r["split"] for r in rows)
    actual = dict(
        pairs=len(rows),
        groups=len({r["group"] for r in rows}),
        test=distribution["test"],
        test_groups=len({r["group"] for r in rows if r["split"] == "test"}),
    )
    if actual != dict(
        pairs=grp["pairs"],
        groups=grp["groups"],
        test=grp["splits"]["test"],
        test_groups=grp["split_groups"]["test"],
    ):
        raise ValueError(f"Different chronology denominators: {d} {version}")
    return actual


def estimates():
    original = load_json(period.SUMMARY)["policies"]
    cut = load_json(OUT / "early-links.json")["revised"]
    omitted = {k: period.excluded(k) for k in EDITS}
    if omitted["all"] or not omitted["archive-plus"] <= omitted["archive"]:
        raise ValueError("Historical samples are not nested")
    tables = {v: [] for v in EDITS}
    limits = {v: [] for v in EDITS}
    samples = {}
    for d in DOMAINS:
        material = list(period.entries(d))
        if not all(0 < r["year"] < 2022 for r in material):
            raise ValueError("Unexpected dates")
        if d == "localization":
            anchor_review.apply([r for r in material if r["split"] in ("test", "external")], "primary")
        samples[d] = {}
        keys = sorted({k for r in material if r["split"] == "test" for k in r["checks"]})
        cache = {}
        for version in EDITS:
            subset = [r for r in material if r["case"] not in omitted[version]]
            reference = original["all" if version == "all" else "archive"]["pairs"][d]
            if version == "archive-plus" and d == "technical-blog":
                reference = cut
            samples[d][version] = denominators(version, d, subset, reference)
            test = [r for r in subset if r["split"] == "test"]
            signature = tuple(r["case"] for r in test)
            if signature not in cache:
                found = []
                for k in keys:
                    triples = [(r["group"], *r["checks"][k]) for r in test if k in r["checks"]]
                    found.append(measure(d, k, triples))
                cache[signature] = found
            for row, band in cache[signature]:
                # Each family gets a separate BH adjustment even for identical observations.
                tables[version].append(row.copy())
                limits[version].append(band)
        print(d, len(keys), len(cache), flush=True)
    for rows in tables.values():
        metrics.adjust_bh(rows)
    return samples, tables, limits


def validate_original(original):
    with TemporaryDirectory() as temp:
        p = Path(temp) / "recreated.csv"
        compare.export(p, original)

        def read_csv(f):
            return list(csv.DictReader(io.StringIO(f.read_text(encoding="utf-8-sig"))))

        for a, b in zip(read_csv(BASELINE), read_csv(p), strict=True):
            if a.keys() != b.keys():
                raise ValueError("Headers changed")
            for k, v in a.items():
                if v == b[k]:
                    continue
                if k in (
                    "domain",
                    "label",
                    "split",
                    "model",
                    "lang",
                    "key",
                    "measure",
                    "n",
                    "groups",
                ) or not math.isclose(float(v), float(b[k]), rel_tol=0, abs_tol=1.01e-9):
                    raise ValueError(f"Different original result: {a['domain']}/{a['key']} {k}")


def corrected(tests):
    return holm([max(r.get("p", 1.0) for r in triplet) for triplet in tests])


def audit(tables, limits):
    common = list(zip(*(tables[v] for v in EDITS), strict=True))
    adjusted = corrected(common)
    labels = domain_table()
    records = []
    for i, (triplet, p) in enumerate(zip(common, adjusted, strict=True)):
        baseline = triplet[0]
        d, name = baseline["domain"], baseline["key"]
        if any((r["domain"], r["key"]) != (d, name) for r in triplet):
            raise ValueError("Unpaired outcome names")
        expected = direction(baseline)
        result = dict(domain=d, label=labels[d]["label"], key=name, measure=baseline["measure"])
        valid = consistent = True
        for version, row in zip(EDITS, triplet, strict=True):
            band = limits[version][i]
            same = stable(row, band, expected)
            valid = valid and band_supports(row, expected)
            consistent = consistent and same
            for k in ("n", "groups", "diff", "group_mean", "p", "q"):
                result[f"{version}_{k}"] = row.get(k)
            result[f"{version}_drop_min"], result[f"{version}_drop_max"] = band or (None, None)
        result.update(
            maximum_p=max(r.get("p", 1.0) for r in triplet),
            holm=p,
            has_all_tests=int(all("p" in r for r in triplet)),
            same_mean_direction=int(bool(expected) and all(direction(r) == expected for r in triplet)),
            stable_direction=int(consistent),
            intervals_support=int(valid),
            conservative=int(consistent and valid and p < LEVEL),
        )
        records.append(result)
    return records


def counts(rows):
    stats = dict(
        endpoints=len(rows),
        at_level={v: sum(r[f"{v}_q"] is not None and r[f"{v}_q"] < LEVEL for r in rows) for v in EDITS},
        n_changed={v: sum(r["all_n"] != r[f"{v}_n"] for r in rows) for v in EDITS},
        holm=sum(r["holm"] < LEVEL for r in rows),
    )
    for k in (
        "has_all_tests",
        "same_mean_direction",
        "stable_direction",
        "intervals_support",
        "conservative",
    ):
        stats[k] = sum(r[k] for r in rows)
    return stats


def main():
    samples, tables, limits = estimates()
    validate_original(tables["all"])
    records = audit(tables, limits)
    if len(records) != 197 or len({(r["domain"], r["key"]) for r in records}) != len(records):
        raise ValueError("Missing registered result")
    with SENSITIVITY.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for edition in EDITS[1:]:
        compare.export(OUT / f"outcomes-{edition}.csv", tables[edition])
    report = dict(
        draws=DRAWS,
        epsilon=TOLERANCE,
        alpha=LEVEL,
        original=sha256(BASELINE),
        original_selection=sha256(period.SUMMARY),
        supplement=sha256(OUT / "early-links.json"),
        domains={
            d: dict(samples=samples[d], **counts([r for r in records if r["domain"] == d])) for d in DOMAINS
        },
        all=counts(records),
        required=counts([r for r in records if r["domain"] in CORE]),
    )
    save_json(SUMMARY, report)
    print(report["all"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
