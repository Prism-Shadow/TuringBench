"""Reconcile every displayed multi-generator trial with its published totals in pure Python."""

from __future__ import annotations

import math
import re
from collections import Counter

from .catalog import RESULTS, load_json

FOLDER = RESULTS / "matched"
KEYS = (
    "all_above",
    "all_below",
    "mixed",
    "ties_at_end",
    "all_equal",
    "complete",
    "abstained",
    "human_flag",
    "opposite",
    "any_alert",
    "all_alerts",
    "any_false_human",
    "reversed",
)


def evaluate(row, sources):
    p, votes = row["p"], row["choices"]
    if (
        set(row) != {"p", "choices"}
        or len(p) != len(votes)
        or len(votes) != len(sources)
        or set(votes) - set("hum")
        or any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1 for x in p)
    ):
        raise ValueError("Invalid scores or direction")
    h = p[0]
    m = p[1:]
    hi, lo = max(m), min(m)
    g = votes[1:]
    return dict(
        all_above=h < lo,
        all_below=h > hi,
        mixed=lo < h < hi,
        ties_at_end=hi != lo and h in (lo, hi),
        all_equal=hi == lo == h,
        complete=votes == "h" + "m" * len(m),
        abstained="u" in votes,
        human_flag=votes[0] == "m",
        opposite="m" in g and "h" in g,
        any_alert="m" in g,
        all_alerts=g == "m" * len(g),
        any_false_human="h" in g,
        reversed=votes[0] == "m" and "h" in g,
    )


def section(r, record):
    meta = r["meta"]
    key = "held" if meta["external"] else "all"
    sources = record["sources"]
    items = record["items"]
    if (
        sources != ["human", *meta["models"]]
        or len(set(sources)) != len(sources)
        or len(items) != meta["n"]
        or sorted({t["case"] for t in items}) != [t["case"] for t in items]
    ):
        raise ValueError("Missing or repeated trials")
    for t in items:
        if set(t) not in ({"case", "native"}, {"case", "native", "equal"}) or not re.fullmatch(
            "[0-9a-f]{24}", t["case"]
        ):
            raise ValueError("Unexpected content in origin viewer")
    panels = {}
    for token, name in (("native", "native"), ("matched", "native"), ("equal", "equal")):
        active = items if token == "native" else [t for t in items if "equal" in t]
        if not active:
            if token in r[key]:
                raise ValueError("Missing length readings")
            continue
        info = r[key][token]
        table = Counter()
        for t in active:
            table.update(evaluate(t[name], sources))
        if info["n"] != len(active) or any(table[k] != info["counts"][k] for k in KEYS):
            raise ValueError("Point and aggregate results disagree")
        panels[token] = dict(
            groups=info["groups"], intervals={k: info["interval"][k] for k in ("all_above", "complete")}
        )
    return dict(domain=meta["domain"], external=meta["external"], panels=panels, sources=sources, items=items)


def pack(engine):
    stats = load_json(FOLDER / (engine + ".json"))
    records = load_json(FOLDER / (engine + "-scores.json"))
    if stats["engine"] != engine or set(stats["archives"]) != set(records):
        raise ValueError("Wrong score archive")
    return {k: section(stats["archives"][k], v) for k, v in records.items()}


def gallery():
    return {k: pack(k) for k in ("review", "counts")}
