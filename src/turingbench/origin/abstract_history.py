"""Compare the archived arXiv originals and the RAID controls linked to their generations."""

from __future__ import annotations

import argparse
from collections import Counter

from .catalog import ARTIFACTS, RESULTS, load_json, matrix, save_json, sha256
from .common import RELEASE, read, uid, write

ANCHORS = RELEASE / "sources/abstracts.jsonl.gz"
REPORT = RESULTS / "abstract-history.json"


def collect():
    from difflib import SequenceMatcher

    from .abstracts import clean, normalized, source_rows

    indexed = {r["ai_locator"]: r for r in read("work/abstracts.jsonl.gz")}
    sources = {}
    original = {}
    for r in source_rows():
        if r["attack"] != "none":
            continue
        if r["model"] == "human":
            original[r["id"]] = r
        if r["id"] in indexed:
            active = indexed[r["id"]]
            if clean(r["generation"]) != active["ai"] or r["source_id"] in sources:
                raise ValueError("Mismatched or reused RAID response")
            sources[r["source_id"]] = active
    if len(sources) != len(indexed):
        raise ValueError("Missing RAID response")
    rows = []
    for k, r in sources.items():
        control = original[k]
        if normalized(r["context"]) != normalized(control["title"]) or r["year"] >= 2022:
            raise ValueError("Unexpected title or edition")
        a, b = normalized(r["human"]), normalized(control["generation"])
        if not a or not b:
            raise ValueError("Empty abstract")
        rows.append(
            dict(
                case=r["case"],
                year=r["year"],
                arxiv=r["locator"],
                raid_reference=k,
                raid_response=r["ai_locator"],
                equal=a == b,
                lengths=[len(a), len(b)],
                similarity=1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio(),
            )
        )
    write(ANCHORS, sorted(rows, key=lambda r: r["case"]))


def scores(data):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from . import direct_eval, evidence, predictions
    from .metrics import grouped_metrics, probability

    name = "abstract"
    trained = load_json(ARTIFACTS / "calibration/abstract.json")
    trained.update(load_json(ARTIFACTS / "direct-calibration/abstract.json"))
    ref = load_json(ARTIFACTS / "reference/abstract.json")["reference"]
    cache = predictions.replay(name)
    direct = direct_eval.replay(name)
    scores = {}
    for variant in ("x", "paraphrase", "synonym"):

        def rows(r):
            return r["x"] if variant == "x" else r.get("stress", {}).get(variant, [])

        active = [r for r in data if rows(r)]
        if not active:
            continue
        g = [r["group"] for r in active for _ in range(2)]
        y = np.tile([0, 1], len(active))
        values = [x for r in active for x in rows(r)]
        z = {
            "reference": [evidence.score(ref, x) for x in values],
            "lora": [cache[uid(evidence.VERSION, name, x)]["margin"] for x in values],
            "direct": [x["margin"] for r in active for x in rows(direct[r["case"]])],
        }
        scores[variant] = {}
        with threadpool_limits(limits=1):
            for engine, vals in z.items():
                cal = trained[engine]
                p = probability(cal, vals)
                scores[variant][engine] = grouped_metrics(y, p, g, cal, draws=1000)[0]
    return scores


def summary():
    rows = matrix("abstract")
    anc = {r["case"]: r for r in read(ANCHORS)}
    if {r["case"] for r in rows} != set(anc) or len(anc) != len({r["arxiv"] for r in anc.values()}):
        raise ValueError("Mismatch with released corpus")
    if any(r["year"] != anc[r["case"]]["year"] for r in rows):
        raise ValueError("Inconsistent year")
    exact = [r for r in rows if anc[r["case"]]["equal"]]
    held = [r for r in rows if r["split"] == "test"]
    kept = [r for r in exact if r["split"] == "test"]
    counts = Counter(r["split"] for r in rows if not anc[r["case"]]["equal"])
    result = dict(
        pairs=len(rows),
        titles=len(anc),
        equal=len(exact),
        different=dict(counts),
        sha256=sha256(ANCHORS),
        all_test=scores(held),
        matched_test=scores(kept),
    )
    save_json(REPORT, result)
    print("pairs", len(rows), "different", counts, "retained", len(kept))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["collect", "summary"])
    if p.parse_args().step == "collect":
        collect()
    else:
        summary()
