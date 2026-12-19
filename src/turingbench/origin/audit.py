"""Streaming integrity checks over the shareable dataset. Requires only Python's standard library."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import (
    ARTIFACTS,
    CORE,
    DATA,
    DOMAINS,
    RESULTS,
    SINGLE,
    domain_table,
    load_json,
    save_json,
    schema,
    sha256,
)
from .common import read, uid
from .evidence import LABELS, VERSION, target

ID = re.compile(r"[0-9a-f]{24}")
SPLITS = {"train", "dev", "cal", "test", "external"}
FIELDS = {
    "case",
    "group",
    "lang",
    "year",
    "source",
    "model",
    "split",
    "x",
    "ai_source",
    "audit",
    "checks",
    "other",
    "other_checks",
    "stress",
}
FLAGS = {
    "same",
    "ai_clipped",
    "ai_selfreport",
    "ai_tokens",
    "prompt",
    "lang_mismatch",
    "phi_clipped",
    "phi_prompt",
    "human_seen",
    "ai_seen",
    "q4_clipped",
    "q4_prompt",
    "clipped",
    "status",
    "matched",
    "verified",
    "duration_gap",
    "n_shots",
    "rates",
    "cuts",
    "edl",
    "alt_edl",
    "preview_mae",
    "n_text",
    "marks",
    "transforms_removed",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def numeric(v, n):
    return (
        isinstance(v, list) and len(v) == n and all(type(x) in (float, int) and math.isfinite(x) for x in v)
    )


def record_check(r, s):
    require(not set(r) - FIELDS, "Unexpected release fields")
    require(0 < r["year"] < 2022 and r["split"] in SPLITS, "Cutoff or split error")
    require(ID.fullmatch(r["case"]) and ID.fullmatch(r["group"]), "Non-opaque case key")
    require(not set(r.get("audit", {})) - FLAGS, "Unexpected metadata")
    held = r["split"] in ("test", "external")
    if not held:
        require(
            not set(r) & {"checks", "other", "stress", "other_checks"}, "Evaluation outputs in fitting data"
        )
    require(held == ("checks" in r), "Missing checks")
    n = len(s["columns"])
    for pair in (r["x"], *r.get("stress", {}).values()):
        require(len(pair) == 2 and all(numeric(v, n) for v in pair), "Bad feature vector")
    for v in r.get("other", {}).values():
        require(numeric(v, n), "Bad alternative vector")
    for measures in (r.get("checks", {}), *r.get("other_checks", {}).values()):
        for key, v in measures.items():
            require(key in s["checks"] and numeric(v, 2), "Unexpected endpoint")
    if "edl" in r.get("audit", {}):
        a = r["audit"]
        expected = list(range(a["n_shots"]))
        for field in ("edl", "alt_edl"):
            order = a[field]
            require(
                sorted(order) == expected and order[:: len(order) - 1] == [0, len(order) - 1],
                "Invalid edit order",
            )


def verify_supervision(d, train, columns):
    path = DATA / "supervision" / f"{d}.jsonl.gz"
    seen = set()
    for r in read(path):
        key = r["case"]
        require(
            set(r) == {"case", "inputs", "targets", "fold"} and key in train and key not in seen,
            "Invalid training key",
        )
        require(r["fold"] == int(uid("cross-fit", train[key])[:10], 16) % 5, "Bad OOF assignment")
        require(len(r["inputs"]) == len(r["targets"]) == 2, "Unpaired supervision")
        for i, (q, y) in enumerate(zip(r["inputs"], r["targets"])):
            require(set(q) == {"cells", "rest"} and type(q["rest"]) is int, "Invalid evidence prompt")
            cells = q["cells"]
            require(len(cells) <= 8 and len({v[0] for v in cells}) == len(cells), "Bad evidence size")
            for j, decile, effect in cells:
                require(
                    0 <= j < len(columns) and 0 <= decile < 10 and type(effect) is int and effect,
                    "Invalid evidence ID",
                )
            require(y == target(q) + LABELS[i], "Evidence record does not match its target")
        seen.add(key)
    require(seen == set(train), "Missing supervised cases")
    return sha256(path)


def inspect_domain(d, global_groups, global_ids):
    s = schema(d)
    path = DATA / f"{d}.jsonl.gz"
    require(sha256(path) == s["sha256"], f"Data checksum failed {d}")
    require(s["domain"] == d and s["columns"] == sorted(s["description"]), "Schema mismatch")
    groups = defaultdict(set)
    counts, variants, transforms, years, models, sources, languages, audits = (Counter() for _ in range(8))
    unique = set()
    train = {}
    collisions = 0
    seen = set()
    held = []
    for r in read(path):
        record_check(r, s)
        key, g, p = r["case"], r["group"], r["split"]
        require(global_groups.setdefault(g, p) == p, "Global cross-split group")
        require(key not in global_ids, "Global case key collision")
        global_ids.add(key)
        counts[p] += 1
        groups[p].add(g)
        for ctr, field in ((years, "year"), (languages, "lang"), (sources, "source"), (models, "model")):
            ctr[r[field]] += 1
        variants.update(r.get("other", {}).keys())
        transforms.update(r.get("stress", {}).keys())
        audits.update(k for k, v in r.get("audit", {}).items() if v is True)
        collisions += r["x"][0] == r["x"][1]
        for k, x in enumerate(r["x"]):
            unique.add(tuple(x))
            if p == "train":
                train[key] = g
                seen.add(tuple(x))
            if p == "test":
                held.append((k, tuple(x)))
    sizes = {p: len(ids) for p, ids in groups.items()}
    require(s["counts"] == dict(counts) and s["groups"] == sizes, "Number of cases or groups differs")
    ref = load_json(ARTIFACTS / "reference" / f"{d}.json")
    require(ref["sha256"] == s["sha256"] and ref["version"] == VERSION, "Mismatched reference")
    require(ref["reference"]["pairs"] == len(train), "Fitting size mismatch")
    supervision = verify_supervision(d, train, s["columns"])
    supplement = 0
    if d in SINGLE:
        extra = DATA / s["supplement"]["file"]
        require(sha256(extra) == s["supplement"]["sha256"], "Supplement checksum failed")
        for r in read(extra):
            require(
                set(r) <= {"case", "group", "y", "model", "source", "x"} and r["y"] in (0, 1),
                "Bad supplemental metadata",
            )
            require(numeric(r["x"], len(s["columns"])), "Bad supplemental record")
            supplement += 1
        require(supplement == sum(s["supplement"]["counts"].values()), "Missing supplement")
    return dict(
        pairs=sum(counts.values()),
        counts=dict(counts),
        groups=sizes,
        min_year=min(years),
        max_year=max(years),
        sources=dict(sources),
        languages=dict(languages),
        generators=dict(models),
        alternatives=dict(variants),
        transformations=dict(transforms),
        identical_vectors=collisions,
        unique_vectors=len(unique),
        seen_test_human=sum(k == 0 and x in seen for k, x in held),
        seen_test_ai=sum(k == 1 and x in seen for k, x in held),
        audit=dict(audits),
        supplement=supplement,
        supervision_sha256=supervision,
    )


def audit(domains):
    domain_table()
    groups = {}
    ids = set()
    items = {}
    for d in domains:
        info = inspect_domain(d, groups, ids)
        print(d, info["pairs"], "pairs", info["identical_vectors"], "same measured vectors", flush=True)
        items[d] = info
    return dict(
        domains=items,
        pairs=len(ids),
        groups=len(groups),
        core_pairs=sum(r["pairs"] for d, r in items.items() if d in CORE),
        train_pairs=sum(r["counts"]["train"] for r in items.values()),
        test_pairs=sum(r["counts"]["test"] for r in items.values()),
        alternatives=sum(sum(r["alternatives"].values()) for r in items.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = audit(args.domains or DOMAINS)
    print({k: v for k, v in data.items() if k != "domains"})
    if args.output:
        if args.domains and args.output.parent.resolve() == RESULTS.resolve():
            p.error("No partial counts in published results")
        save_json(args.output, data)
    elif not args.domains and (RESULTS / "audit.json").exists():
        require(load_json(RESULTS / "audit.json") == data, "Stale release totals")
