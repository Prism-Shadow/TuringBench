"""Optional diagnostic with one extreme score per calibration group, separately by class."""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

from .catalog import (
    ARTIFACTS,
    DOMAINS,
    RESULTS,
    load_json,
    matrix,
    save_json,
    schema,
    sha256,
)
from .common import uid
from .evidence import VERSION, score
from .writing import TEXT_DOMAINS

FOLDER = ARTIFACTS / "group-ranks"
ALPHA = 0.05


def calibrators(samples):
    groups = defaultdict(lambda: [[], []])
    for g, h, m in samples:
        groups[g][0].append(h)
        groups[g][1].append(m)
    if not groups:
        raise ValueError("Empty calibration")
    return dict(
        human=sorted(max(h) for h, m in groups.values()), model=sorted(min(m) for h, m in groups.values())
    )


def values(cal, z):
    human = cal["human"]
    model = cal["model"]
    g = len(human)
    if not g or g != len(model):
        raise ValueError("Unpaired groups")
    left = (1 + g - bisect.bisect_left(human, z)) / (g + 1)
    right = (1 + bisect.bisect_right(model, z)) / (g + 1)
    return left, right


def result(cal, z):
    left, right = values(cal, z)
    groups = len(cal["human"])
    return dict(
        groups=groups,
        human_tail=left,
        model_tail=right,
        alpha=ALPHA,
        retained=[k for k, p in zip(("human", "model"), (left, right)) if p > ALPHA],
        resolution=1 / (groups + 1),
    )


@lru_cache(maxsize=32)
def load(d):
    if d not in DOMAINS:
        raise ValueError("No such domain")
    path = FOLDER / (d + ".json")
    if not path.is_file():
        return None
    record = load_json(path)
    if record["data"] != schema(d)["sha256"]:
        raise ValueError("Changed calibration data")
    return record


def diagnostic(d, engine, z):
    record = load(d)
    if not record or engine not in record["ranks"]:
        return None
    v = result(record["ranks"][engine], z)
    kept = v["retained"]
    if v["resolution"] > ALPHA:
        message = "校准组不到 19 个，按组复核无法区分两种来源。"
    elif len(kept) == 2:
        message = "按组复核时，两种来源都仍可能。"
    elif not kept:
        message = "按组复核时，两类都不太相符。请优先检查领域和取样方式。"
    else:
        message = "按组复核时，仅保留" + ("历史人类" if kept[0] == "human" else "模型") + "来源。"
    v["description"] = message
    return v


def evaluate(cal, examples):
    labels = Counter()
    excluded = [set(), set()]
    n = [0, 0]
    groups = set()
    for g, h, m in examples:
        groups.add(g)
        for side, z in enumerate((h, m)):
            a, b = values(cal, z)
            labels[("human" if a > ALPHA else "") + ("model" if b > ALPHA else "")] += 1
            if (a, b)[side] <= ALPHA:
                excluded[side].add(g)
                n[side] += 1
    total = sum(labels.values())
    return dict(
        groups=len(groups),
        n=total,
        human_groups_missed=len(excluded[0]),
        model_groups_missed=len(excluded[1]),
        human_risk=len(excluded[0]) / len(groups),
        model_risk=len(excluded[1]) / len(groups),
        human_missed=n[0],
        model_missed=n[1],
        single=(labels["human"] + labels["model"]) / total,
        both=labels["humanmodel"] / total,
        neither=labels[""] / total,
        model_only=labels["model"],
        human_only=labels["human"],
    )


def collisions(rows):
    seen = {tuple(x) for r in rows if r["split"] == "train" for x in r["x"]}
    cells = defaultdict(lambda: [0, 0])
    equal = 0
    for r in rows:
        if r["split"] != "test":
            continue
        a, b = r["x"]
        equal += a == b
        cells[tuple(a)][0] += 1
        cells[tuple(b)][1] += 1
    shared = {k: v for k, v in cells.items() if min(v) > 0}
    n = sum(sum(q) for q in cells.values())
    return dict(
        n=n,
        unique=len(cells),
        identical_pairs=equal,
        shared=len(shared),
        same_human=sum(q[0] for q in shared.values()),
        same_model=sum(q[1] for q in shared.values()),
        observed_training=sum(sum(q) for k, q in cells.items() if k in seen),
        irreducible_here=sum(min(q) for q in shared.values()),
    )


def domain(d):
    from . import predictions

    ref_path = ARTIFACTS / "reference" / (d + ".json")
    rows = matrix(d, ["train", "cal", "test", "external"])
    groups = collisions(rows)
    held = [v for v in rows if v["split"] != "train"]
    del rows
    ref = load_json(ref_path)["reference"]
    info = dict(data=schema(d)["sha256"], reference=sha256(ref_path), ranks={})
    res = {}
    for engine in ("reference", "lora", "direct"):
        if engine == "direct" and d not in TEXT_DOMAINS:
            continue
        if engine == "lora":
            cache = predictions.replay(d)
            info[engine] = load_json(ARTIFACTS / "training.json")["adapter_sha256"]
        elif engine == "direct":
            from .direct_eval import replay

            cache = replay(d)
            info[engine] = load_json(ARTIFACTS / "training-direct.json")["adapter_sha256"]
        table = defaultdict(list)
        for r in held:
            if engine == "lora":
                pair = [cache[uid(VERSION, d, x)]["margin"] for x in r["x"]]
            elif engine == "direct":
                pair = [o["margin"] for o in cache[r["case"]]["x"]]
            else:
                pair = [score(ref, x) for x in r["x"]]
            table[r["split"]].append((r["group"], *pair))
        cal = calibrators(table.pop("cal"))
        info["ranks"][engine] = cal
        res[engine] = {k: evaluate(cal, v) for k, v in table.items()}
    save_json(FOLDER / (d + ".json"), info)
    return dict(cal_groups=schema(d)["groups"]["cal"], collisions=groups, engines=res)


def run():
    from .catalog import CORE

    all_results = {}
    for d in DOMAINS:
        all_results[d] = domain(d)
        print(d, all_results[d]["collisions"]["irreducible_here"], flush=True)
    macro = {}
    for engine in ("reference", "lora", "direct"):
        ds = CORE if engine != "direct" else sorted(TEXT_DOMAINS)
        macro[engine] = {
            k: mean(all_results[d]["engines"][engine]["test"][k] for d in ds)
            for k in ("single", "both", "neither", "human_risk", "model_risk")
        }
        macro[engine]["domain_count"] = len(ds)
    save_json(RESULTS / "group-ranks.json", dict(alpha=ALPHA, domains=all_results, macro=macro))


if __name__ == "__main__":
    run()
