"""Paired offline link access; hold the documents fixed while comparing 6 stylesheets per task."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from . import link_access as src
from .catalog import RESULTS, load_json, save_json, sha256
from .common import read
from .group_alerts import adjusted
from .metrics import paired, rand

SUMMARY = RESULTS / "link-access.json"
PRIMARY = ("vertical", "tab_hit")
REGIONS = {"body": 11, "footer": 5, "nav": 24}
DRAWS = 19999


def measures(r):
    if r is None:
        return None
    out = {}
    keys = ("vertical", "centered", "tab")
    for area, size in (("all", src.N), *REGIONS.items()):
        prefix = "" if area == "all" else area + "_"
        for k in keys:
            v = r[area][k]
            n = sum(v.values())
            if set(v) - set(src.STATES) or any(not isinstance(t, int) or t < 0 for t in v.values()):
                raise ValueError("Unknown link state")
            if n > size or (k != "tab" and n != size):
                raise ValueError("Wrong denominator")
            field = k if k != "tab" else "tab_hit"
            out[prefix + field] = v.get("hit", 0) / size
            if k == "tab":
                out[prefix + "focus"] = n / size
    for k in keys:
        v = Counter()
        for area in REGIONS:
            v.update(r[area][k])
        if v != r["all"][k]:
            raise ValueError("Disjoint areas required")
    if r["tab"] != sum(r["all"]["tab"].values()) or r["tab_hit"] != r["all"]["tab"].get("hit", 0):
        raise ValueError("Invalid Tab reachability")
    for field in PRIMARY:
        out[field + "_all"] = int(out[field] == 1)
    out.update(
        horizontal_focus=r["tab_horizontal"] / src.N,
        backwards=int(r["backtrack"] > 0),
        reversed_order=int(r["order_reversal"] > 0),
        sidebar=int(r["sidebar_step"] is not None),
    )
    return out


def pvalue(groups, h, m, key, draws=DRAWS):
    delta = defaultdict(float)
    for g, left, right in zip(groups, h, m, strict=True):
        delta[g] += right - left
    values = np.array([delta[g] for g in sorted(delta)])
    observed = abs(values.sum())
    if observed < 1e-12:
        return 1.0
    gen = rand("links-swap", key)
    extreme = 0
    for i in range(0, draws, 2048):
        signs = gen.integers(2, size=(min(draws - i, 2048), len(values)), dtype=np.int8) * 2 - 1
        extreme += int((np.abs(signs @ values) >= observed - 1e-11).sum())
    return (1 + extreme) / (1 + draws)


def compare(rows, name, width, section, draws=2000):
    tag = str(width)
    differences = []
    grouped = []
    attempts = []
    for row in rows:
        base = row["systems"]["human"]["views"][tag]
        candidate = row["systems"][name]["views"][tag]
        a, b = measures(base), measures(candidate)
        attempts.append({k: (b[k] if b else 0) for k in PRIMARY})
        if a is None or b is None:
            continue
        differences.append((a, b))
        grouped.append(row["group"])
    tests = {}
    primary = section == "test" and width in (1280, 390)
    if differences:
        for field in differences[0][0]:
            h, m = zip(*((a[field], b[field]) for a, b in differences), strict=True)
            key = ("link-access", section, name, width, field)
            planned = primary and field in PRIMARY
            stats = paired(grouped, h, m, key, draws=draws if planned else 0, tests=False)
            if planned:
                stats["p"] = pvalue(grouped, h, m, key)
            tests[field] = stats
    return dict(
        tried=len(rows),
        n=len(grouped),
        groups=len(set(grouped)),
        all_attempts={k: mean(r[k] for r in attempts) if attempts else None for k in PRIMARY},
        indicators=tests,
    )


def verify():
    meta = load_json(src.META)
    if sha256(src.DEST) != meta["sha256"]:
        raise ValueError("Changed access data")
    docs = list(read(src.DEST))
    if len(docs) != len({r["case"] for r in docs}) or len(docs) != meta["themes"]:
        raise ValueError("Missing pages")
    repeats = changes = 0
    for row in docs:
        expected = set(src.SYSTEMS if row["split"] == "test" else ("human", "q4", "q25"))
        if set(row["systems"]) != expected:
            raise ValueError("Unknown group of systems")
        for v in row["systems"].values():
            if set(v["views"]) != set(map(str, src.WIDTHS)):
                raise ValueError("Incomplete viewports")
            for w, reading in v.get("repeat", {}).items():
                measures(reading)
                repeats += 1
                changes += int(reading != v["views"][w])
    if (repeats, changes) != (meta["repeats"], meta["changes"]):
        raise ValueError("Changed replay counts")
    return docs


def main():
    data = verify()
    output = []
    tests = {}
    for name in src.SYSTEMS[1:]:
        cases = [r for r in data if name in r["systems"]]
        held = [r for r in cases if r["split"] == "test"]
        extra = [r for r in cases if r["split"] != "test"]
        selections = {"test": held, "not_clipped": [r for r in held if not r["systems"][name]["clipped"]]}
        if extra:
            selections["other"] = extra
        for scope, rows in selections.items():
            for width in src.WIDTHS:
                record = compare(rows, name, width, scope)
                for k, v in record["indicators"].items():
                    if "p" in v:
                        tests[name, width, k] = v
                output.append(dict(system=name, scope=scope, width=width, **record))
    if len(tests) != 20:
        raise ValueError("Incomplete primary family")
    for k, p in adjusted({k: v["p"] for k, v in tests.items()}).items():
        tests[k]["holm"] = p
    save_json(SUMMARY, dict(results=output, draws=2000, swaps=DRAWS, tests=len(tests)))
    print("comparisons", len(tests), "layouts", len(output))


if __name__ == "__main__":
    main()
