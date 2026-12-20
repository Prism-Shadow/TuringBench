"""Paired descriptive differences, explicitly distinct from claims about quality."""

from collections import defaultdict

import numpy as np
from core import DATA, OUT, SEED, index, read, require, save_rows, write
from corpus import DOCS, MATCHED, PAIRS
from evidence import FEATURES

RESULTS = OUT / "results"


def describe(pairs, metrics, docs, view, scope):
    by_source = defaultdict(list)
    for p in pairs:
        by_source[p["source_id"]].append(p)
    groups = sorted({p["group"] for p in pairs})
    if len(groups) < 2:
        return []
    gid = {v: i for i, v in enumerate(groups)}
    key_names = ["units"] + [v[0] for v in FEATURES]
    labels = ["篇幅"] + [v[1] for v in FEATURES]
    units = ["中文按汉字数，英文按英文词数"] + [v[2] for v in FEATURES]

    def measures(k):
        return [docs[k]["units"]] + [metrics[k]["x"][q] for q in key_names[1:]]

    human = []
    machine = []
    group_index = []
    for sid, ps in sorted(by_source.items()):
        h = np.mean([measures(x["human_id"]) for x in ps], axis=0)
        m = np.mean([measures(x["ai_id"]) for x in ps], axis=0)
        human.append(h)
        machine.append(m)
        group_index.append(gid[ps[0]["group"]])
    human = np.array(human)
    machine = np.array(machine)
    diff = machine - human
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=1500)[:, group_index]
    estimates = (w @ diff) / w.sum(1, keepdims=True)
    lows, highs = np.quantile(estimates, [0.025, 0.975], axis=0)
    result = []
    for k, key in enumerate(key_names):
        result.append(
            dict(
                view=view,
                scope=scope,
                metric=key,
                name=labels[k],
                definition=units[k],
                sources=len(by_source),
                groups=len(groups),
                historical=round(float(human[:, k].mean()), 5),
                generated=round(float(machine[:, k].mean()), 5),
                difference=round(float(diff[:, k].mean()), 5),
                low=round(float(lows[k]), 5),
                high=round(float(highs[k]), 5),
                fraction_increased=round(float(np.mean(diff[:, k] > 0)), 5),
                fraction_decreased=round(float(np.mean(diff[:, k] < 0)), 5),
            )
        )
    return result


def calculate():
    allpairs = [p for p in read(PAIRS) if p["split"] == "test"]
    metrics = index(DATA / "metrics.jsonl.gz")
    records = []
    for view, path in (("full", DOCS), ("matched", MATCHED)):
        docs = index(path)
        if view == "matched":
            ids = {(row["pair_id"], row["y"]): row["id"] for row in docs.values()}
            pairs = [dict(p, human_id=ids[p["id"], 0], ai_id=ids[p["id"], 1]) for p in allpairs]
        else:
            pairs = allpairs
        for axis in ("track", "domain", "lang"):
            for name in sorted({p[axis] for p in pairs}):
                subset = [p for p in pairs if p[axis] == name]
                records.extend(describe(subset, metrics, docs, view, axis + "/" + name))
        records.extend(describe(pairs, metrics, docs, view, "all"))
    save_rows(RESULTS / "paired_differences.jsonl", records)
    fields = [
        "view",
        "scope",
        "name",
        "sources",
        "groups",
        "historical",
        "generated",
        "difference",
        "low",
        "high",
        "fraction_increased",
        "fraction_decreased",
        "definition",
    ]
    write(
        RESULTS / "paired_differences.tsv",
        "\ufeff"
        + "\t".join(fields)
        + "\n"
        + "".join("\t".join(str(x[k]) for k in fields) + "\n" for x in records),
    )
    for r in records:
        if r["view"] == "matched" and r["metric"] == "units":
            require(abs(r["difference"]) < 1e-8, "unequal length")
    print("paired statistics", len(records))


if __name__ == "__main__":
    calculate()
