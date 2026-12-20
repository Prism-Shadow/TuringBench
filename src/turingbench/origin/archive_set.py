"""Rebuild the historical text reader's sample without raw texts or any model score."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import (
    ARTIFACTS,
    DATA,
    RESULTS,
    STUDIES,
    load_json,
    save_json,
    schema,
    sha256,
)
from .common import dump, read, write
from .writing import TEXT_DOMAINS

VERSION = "archive-text-1"
POLICY = "archive"
DOMAINS = tuple(sorted(TEXT_DOMAINS))
SOURCES = ("text", "qa", "abstracts")
OUTPUT = DATA / "archive-text"
MODEL = ARTIFACTS / "archive-text"
ADAPTER = MODEL / "adapter"
CACHE = RESULTS / "archive-text" / "cache"
SUMMARY = RESULTS / "archive-text" / "summary.json"
SELECTION = OUTPUT / "selection.json"
REPEATS = OUTPUT / "overlap.jsonl.gz"
ADS = DATA / "copy-history.jsonl.gz"
SCRATCH = Path("work/archive-fit")
BUILD = SCRATCH / "build"
STUDY = BUILD / "research/origin24"
FIELDS = ("case", "group", "split", "lang", "year", "x")


def path(home, d):
    if d not in DOMAINS:
        raise ValueError("Only the twelve text domains have a historical reader")
    return home / (d + ".jsonl.gz")


def keep_ad(flags):
    return flags["candidate_count"] == 1 and flags["attributes_same"] is True


def eligible(d):
    from .period import excluded

    skip = excluded(POLICY)
    lookup = {r["case"]: r for r in read(ADS)} if d == "copywriting" else {}
    source = path(DATA, d)
    if sha256(source) != schema(d)["sha256"]:
        raise ValueError("Source observations have changed")
    for row in read(source):
        if not 0 < row["year"] < 2022:
            raise ValueError("Missing historical date")
        c = row["case"]
        if d == "copywriting":
            version = lookup.pop(c)
            if version["x"]["study"] != row["x"][0]:
                raise ValueError("Product did not match historical source")
            if not keep_ad(version["flags"]):
                continue
            row["x"][0] = version["x"]["original"]
        if c not in skip:
            yield {k: row[k] for k in FIELDS}
    if lookup:
        raise ValueError("Unused historical versions")


def describe(rows, seen, groups):
    counts = Counter()
    by_split = defaultdict(set)
    lang = defaultdict(Counter)
    h = hashlib.sha256()
    for row in rows:
        c, g, split = row["case"], row["group"], row["split"]
        if c in seen or groups.setdefault(g, split) != split:
            raise ValueError("Duplicate case or cross-partition group")
        seen.add(c)
        counts[split] += 1
        by_split[split].add(g)
        lang[split][row["lang"]] += 1
        h.update((dump(row) + "\n").encode("utf-8"))
    return dict(
        pairs=sum(counts.values()),
        counts=dict(counts),
        groups={s: len(items) for s, items in by_split.items()},
        languages={s: dict(items) for s, items in lang.items()},
        content_sha256=h.hexdigest(),
    )


def selected(d):
    rows = list(eligible(d))
    actual = describe(rows, set(), {})
    if actual != load_json(SELECTION)["domains"][d]:
        raise ValueError("Stale historical index")
    return rows


def summarize(stage=False):
    from .period import EXCLUSIONS
    from .period import SUMMARY as PERIOD

    seen, groups = set(), {}
    domains = {}
    archive = load_json(PERIOD)["policies"][POLICY]["pairs"]
    if {d for name in SOURCES for d in STUDIES[name]} != set(DOMAINS):
        raise ValueError("Unrecognized text registry")
    if sha256(ADS) != load_json(RESULTS / "zh-provenance.json")["copywriting"]["records"]:
        raise ValueError("Historical product versions have changed")
    for d in DOMAINS:
        rows = list(eligible(d))
        info = domains[d] = describe(rows, seen, groups)
        if d != "copywriting" and info["counts"] != archive[d]["splits"]:
            raise ValueError("Wrong chronology subset")
        if stage:
            root = STUDY / "data"
            target = path(root, d)
            write(target, rows)
            s = schema(d)
            s.update(counts=info["counts"], groups=info["groups"], sha256=sha256(target))
            save_json(root / "schema" / (d + ".json"), s)
    counts = Counter()
    for info in domains.values():
        counts.update(info["counts"])
    selection = dict(
        version=VERSION,
        domains=domains,
        pairs=len(seen),
        counts=dict(counts),
        groups=dict(Counter(groups.values())),
        policy=POLICY,
        period_exclusions=sha256(EXCLUSIONS),
        products=sha256(ADS),
        removed_products=archive["copywriting"]["pairs"] - domains["copywriting"]["pairs"],
    )
    save_json(SELECTION, selection)
    if stage:
        save_json(SCRATCH / "selection.json", selection)
    print("archive-text", len(seen), len(groups), counts, selection["removed_products"], flush=True)


if __name__ == "__main__":
    summarize()
