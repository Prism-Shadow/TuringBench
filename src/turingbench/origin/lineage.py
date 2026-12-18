"""Summarize human-side years and correlated task families using the published source keys."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import combinations

from .catalog import CORE, DATA, DOMAINS, RESULTS, domain_table, save_json
from .common import RELEASE, read

REGISTRY = RELEASE / "sources/collections.csv"
OUTPUT = RESULTS / "collections.csv"
GRAPH = RESULTS / "lineage.json"
PARTS = ("train", "dev", "cal", "test", "external")


def registry():
    with REGISTRY.open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    out = {r["source"]: r for r in entries}
    if len(out) != len(entries) or any(not all(r.values()) for r in entries):
        raise ValueError("Incomplete source table")
    return out


@lru_cache(maxsize=512)
def match(label, patterns):
    keys = [s for s in patterns if fnmatchcase(label, s)]
    if len(keys) != 1:
        raise ValueError("Expected a unique collection for " + label)
    return keys[0]


def summarize():
    names = domain_table()
    sources = registry()
    keys = tuple(sources)
    observed = set()
    sections = {}
    pairs = Counter()
    groups = defaultdict(set)
    group_split = {}
    for d in DOMAINS:
        for r in read(DATA / f"{d}.jsonl.gz"):
            k = match(r["source"], keys)
            if not 0 < r["year"] < 2022:
                raise ValueError("Non-historical label")
            observed.add(k)
            row = sections.setdefault(
                (d, k),
                dict(
                    windows=Counter(),
                    years=Counter(),
                    groups=set(),
                    test=set(),
                    models=Counter(),
                    langs=Counter(),
                ),
            )
            g = r["group"]
            stage = r["split"]
            if stage not in PARTS or group_split.setdefault(g, stage) != stage:
                raise ValueError("Cross-split group")
            groups[g].add(d)
            pairs[d, stage] += 1
            row["windows"][stage] += 1
            row["years"][r["year"]] += 1
            row["models"][r["model"]] += 1
            row["langs"][r["lang"]] += 1
            row["groups"].add(g)
            if stage == "test":
                row["test"].add(g)
    if set(keys) != observed:
        raise ValueError("Unmatched collection")
    label_fields = [
        "family",
        "domain",
        "label",
        "collection",
        "source",
        "date_basis",
        "method",
        "first_year",
        "last_year",
        "pairs",
        *PARTS,
        "groups",
        "test_groups",
        "grouping",
        "scope",
        "languages",
        "models",
        "years",
        "homepage",
    ]

    def joined(counts):
        return " | ".join(f"{k} ({v})" for k, v in sorted(counts.items()))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=label_fields, lineterminator="\n")
        writer.writeheader()
        for (d, k), q in sorted(sections.items()):
            writer.writerow(
                dict(
                    domain=d,
                    **names[d],
                    **sources[k],
                    first_year=min(q["years"]),
                    last_year=max(q["years"]),
                    pairs=sum(q["windows"].values()),
                    groups=len(q["groups"]),
                    test_groups=len(q["test"]),
                    languages=joined(q["langs"]),
                    models=joined(q["models"]),
                    years=joined(q["years"]),
                    **{s: q["windows"][s] for s in PARTS},
                )
            )

    shared = defaultdict(Counter)
    for g, ds in groups.items():
        for a, b in combinations(sorted(ds), 2):
            shared[a + "__" + b][group_split[g]] += 1

    def stats(active):
        out = {}
        for part in [*PARTS, "all"]:
            eligible = [
                ds & active
                for k, ds in groups.items()
                if (part == "all" or group_split[k] == part) and ds & active
            ]
            out[part] = dict(
                pairs=sum(v for (d, s), v in pairs.items() if d in active and (part == "all" or s == part)),
                groups=len(eligible),
                domain_groups=sum(map(len, eligible)),
                in_multiple=sum(len(g) > 1 for g in eligible),
            )
        return out

    info = dict(
        sources=len(keys),
        cells=len(sections),
        shared=dict(shared),
        core=stats(set(CORE)),
        extras=stats(set(DOMAINS) - set(CORE)),
        combined=stats(set(DOMAINS)),
    )
    save_json(GRAPH, info)
    return info


if __name__ == "__main__":
    report = summarize()
    print(report["sources"], report["cells"], report["combined"]["all"])
