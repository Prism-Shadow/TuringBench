"""Question-matched contrasts on public technical continuation counts."""

from __future__ import annotations

from collections import Counter
from statistics import NormalDist

import numpy as np

from . import archive_set
from . import technical as t
from .catalog import load_json, save_json, sha256
from .common import read

METRICS = (
    "specific",
    "condition",
    "any_name",
    "extended",
    "grounded_new",
    "exclusive",
    "exclusive_names",
    "supported",
    "identifiers",
    "other_only",
    "technical",
    "numbers",
    "names",
    "any_number",
    "name_else",
    "digit_else",
    "neither",
    "shared",
    "length",
)
BINARY = {"condition", "any_name", "any_number", "extended", "grounded_new"}
COMPARISONS = 3 * len(t.DOMAINS)
CRITICAL = NormalDist().inv_cdf(1 - 0.05 / (2 * COMPARISONS))


def value(row, metric):
    if metric in BINARY or metric == "length":
        return row[metric]
    return row[metric] * 100 / row["length"]


def comparison(values, groups, interval=False):
    x = np.asarray(values, dtype=float)
    if not len(x) or x.shape != (len(groups), len(t.VERSIONS)) or not np.isfinite(x).all():
        raise ValueError("Incomplete matched systems")
    h = x[:, 0]
    mean = x[:, 1:].mean(axis=1)
    d = mean - h
    unique, gid, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    g = len(unique)
    n = len(h)
    diff = float(d.mean())
    se, bounds = None, None
    if interval and g >= 30:
        u = np.bincount(gid, weights=d - diff)
        se = float(np.sqrt(g / (g - 1) * (u @ u)) / n)
        bounds = [diff - CRITICAL * se, diff + CRITICAL * se]
    return dict(
        human=float(h.mean()),
        mean_model=float(mean.mean()),
        difference=diff,
        groups=g,
        n=n,
        group_weighted=float(np.mean(np.bincount(gid, weights=d) / sizes)),
        system_delta={
            k: float(v) for k, v in zip(t.VERSIONS[1:], (x[:, 1:] - h[:, None]).mean(axis=0), strict=True)
        },
        higher=int((d > 1e-9).sum()),
        lower=int((d < -1e-9).sum()),
        se=se,
        interval=bounds,
    )


def panel(rows, mode="equal", *, primary=False):
    if not rows:
        return {}
    groups = [r["group"] for r in rows]
    return {
        k: comparison(
            [[value(q[mode][v], k) for v in t.VERSIONS] for q in rows], groups, primary and k in METRICS[:3]
        )
        for k in METRICS
    }


def validate(rows, meta):
    seen = set()
    documents = {}
    held = {
        q["case"]: (d, q["group"], q["lang"])
        for d in t.DOMAINS
        for q in archive_set.selected(d)
        if q["split"] == "test"
    }
    for r in rows:
        key = r["case"]
        if key in seen or held.pop(key, None) != (r["domain"], r["group"], r["lang"]):
            raise ValueError("Unmatched technical material")
        seen.add(key)
        g = (r["archive"], r["group"])
        if r["archive"] not in t.ARCHIVES or documents.setdefault(r["doc"], g) != g:
            raise ValueError("Changed document group")
        if r["reason"] in ("kept", "short"):
            if (r["reason"] == "kept") != (r["budget"] >= t.MIN_LENGTH):
                raise ValueError("Different length criterion")
            if r["budget"] != min(v["length"] for v in r["whole"].values()) or any(
                v["length"] != r["budget"] for v in r["equal"].values()
            ):
                raise ValueError("Invalid matched budget")
            for mode in ("equal", "whole"):
                if set(r[mode]) != set(t.VERSIONS):
                    raise ValueError("Missing matched continuation")
                for item in r[mode].values():
                    if (
                        any(type(x) is not int or x < 0 for x in item.values())
                        or any(item[k] not in (0, 1) for k in BINARY)
                        or item["known"] > item["cited"]
                        or item["identifiers"] > item["specific"]
                        or not item["exclusive_names"]
                        <= item["exclusive"]
                        <= item["specific"]
                        <= item["supported"]
                        or item["technical"]
                        != sum(item[k] for k in ("specific", "neither", "shared", "other_only"))
                    ):
                        raise ValueError("Invalid comparison count")
    if held or any(meta[d] != Counter(r["reason"] for r in rows if r["domain"] == d) for d in t.DOMAINS):
        raise ValueError("Missing technical items")
    for r in rows:
        if "other" in r:
            archive, group = documents[r["other"]]
            if archive != r["archive"] or group == r["group"]:
                raise ValueError("Invalid negative control")


def assess(rows):
    eligible = [r for r in rows if r["reason"] == "kept"]
    extended = [r for r in rows if r["reason"] in ("kept", "short")]
    refs = {}
    for k in t.VERSIONS:
        cases = [r["references"][k] for r in rows if k in r.get("references", {})]
        refs[k] = dict(
            n=len(cases), mentioned=sum(v["mentions"] for v in cases), known=sum(v["known"] for v in cases)
        )
    return dict(
        n=len(rows),
        kept=len(eligible),
        documents=len({r["doc"] for r in eligible}),
        groups=len({r["group"] for r in eligible}),
        reused=len(eligible) - len({r["other"] for r in eligible}),
        median_reference=float(np.median([r["reference"] for r in eligible])),
        median_control=float(np.median([r["control"] for r in eligible])),
        matched=panel(eligible, primary=True),
        whole=panel(eligible, "whole"),
        all_nonempty=panel(extended, "whole"),
        archives={
            s: panel([r for r in eligible if r["archive"] == s]) for s in sorted({r["archive"] for r in rows})
        },
        citations=refs,
    )


def summary():
    meta = load_json(t.INDEX)
    if (
        meta["sha256"] != sha256(t.MEASURES)
        or meta["selection"] != sha256(archive_set.SELECTION)
        or meta["systems"] != list(t.VERSIONS)
    ):
        raise ValueError("Different technical data or version")
    records = list(read(t.MEASURES))
    validate(records, meta)
    studies = {d: assess([q for q in records if q["domain"] == d]) for d in t.DOMAINS}
    save_json(
        t.SUMMARY,
        dict(
            domains=studies,
            comparisons=COMPARISONS,
            critical=CRITICAL,
            measures=sha256(t.INDEX),
            primary=METRICS[:3],
        ),
    )
    for d, out in studies.items():
        print(d, out["n"], out["kept"], out["groups"], out["documents"], flush=True)
        for field in METRICS[:3]:
            print(field, out["matched"][field], flush=True)


if __name__ == "__main__":
    summary()
