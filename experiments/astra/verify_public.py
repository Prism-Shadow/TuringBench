"""Check public joins and recompute reported metrics without the private text archive."""

from collections import Counter
from math import isfinite

from core import HERE, index, load, read, require
from evidence import KEYS
from measurement import score


def verify_pairs():
    docs = index(HERE / "features.jsonl.gz")
    pairs = index(HERE / "supplement/all-pairs.jsonl")
    reviewed = index(HERE / "supplement/pairs-reviewed.jsonl")
    excluded = load(HERE / "supplement/topic-exceptions.json")["removed"]
    require(len(docs) == 2145 and len(pairs) == 1240 and len(reviewed) == 1236, "record counts")
    require(reviewed == {k: v for k, v in pairs.items() if k not in {r["id"] for r in excluded}},
            "reviewed pairs")
    groups = {}
    for d in docs.values():
        require(set(d["x"]) == set(KEYS) and all(map(isfinite, d["x"].values())), "features")
        require(groups.setdefault(d["group"], d["split"]) == d["split"], "group leakage")
    require(Counter(d["split"] for d in docs.values()) == dict(train=1186, dev=188, cal=241, test=530),
            "split counts")
    for side, y in (("human_id", 0), ("ai_id", 1)):
        ids = {p[side] for p in pairs.values()}
        require(ids == {k for k, r in docs.items() if r["y"] == y}, "incomplete pair coverage")
        for p in pairs.values():
            d = docs[p[side]]
            require(all(d[k] == p[k] for k in ("source_id", "group", "split", "domain", "lang")),
                    "pair mismatch")
    print(f"{len(docs)} documents, {len(pairs)} pairs, {len(reviewed)} after topic exclusions")
    return docs, pairs


def check_scores(name, rows, expected, field="p_ai"):
    actual = score(rows, field)
    require(actual == expected["methods"][field] and len(rows) == expected["documents"], name)
    print(f"{name}: n={len(rows)}, AUC={actual['auc']:.6f}, balanced accuracy={actual['balanced_accuracy']:.2%}")


def main():
    docs, pairs = verify_pairs()
    results = HERE / "results"
    primary = load(results / "metrics.json")
    extra = load(HERE / "supplement/metrics.json")["metrics"]["additional"]
    for folder, added in (("results", False), ("supplement", True)):
        subset = {k: p for k, p in pairs.items()
                  if p["split"] == "test" and (docs[p["ai_id"]]["phase"] == "post_training") == added}
        for view in ("full", "matched"):
            rows = list(read(HERE / folder / f"{view}_test.jsonl"))
            expected_ids = {(p["id"] if view == "matched" else None, p[side])
                            for p in subset.values() for side in ("human_id", "ai_id")}
            seen = set()
            for r in rows:
                doc_id = r["id"] if view == "full" else r["parent_id"]
                seen.add((r.get("pair_id"), doc_id))
                require(all(docs[doc_id][k] == r[k] for k in ("source_id", "group", "y", "split")),
                        "prediction metadata")
            require(seen == expected_ids and len(seen) == len(rows), "test coverage")
            target = extra[view] if added else primary[view]["all"]
            check_scores(f"{folder}/{view}", rows, target)
    probe = [r for r in read(results / "units_probe.jsonl.gz") if r["wave"] == "main"]
    check_scores("units only", probe, load(results / "units_probe.json")["main"], "p_units")


if __name__ == "__main__":
    main()
