"""Check the adapter's selected evidence against fresh, one-term-removed predictions."""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from pathlib import Path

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
from .common import dump, read, uid, write
from .decoder import ADAPTER, Codec, load_adapter, predict
from .evidence import CUES, EMPTY, VERSION, calibrated, eligible_codes, table
from .predictions import replay
from .segments import MIN_CHANGE

CACHE = RESULTS / "influence"
METHOD = "remove-centered-term-1"
MESSAGES = {
    "consistent": "移除此项后的分数变化支持该方向",
    "small": "移除此项后变化很小",
    "opposite": "移除此项后的变化与统计方向相反",
}


def tasks(ref, x, codes):
    original = table(ref, x)
    tests = {}
    if len(codes) != 4:
        raise ValueError("Wrong number of evidence slots")
    for k, c in enumerate(codes):
        if c not in eligible_codes(original, codes[:k]):
            raise ValueError("Unexpected or repeated evidence ID")
        if c == EMPTY:
            continue
        j = original["cells"][CUES.index(c)][0]
        others = [t for t in ref["terms"] if t["index"] != j]
        if len(others) != len(ref["terms"]) - 1 or j in tests:
            raise ValueError("Invalid term index")
        tests[j] = table({**ref, "terms": others}, x)
    return tests


def check(z, without, effect):
    change = z - without
    if abs(change) < MIN_CHANGE:
        return "small"
    return "consistent" if change * effect > 0 else "opposite"


def annotate(result, changes, cal, s):
    """A contribution is an exact reference term. The deletion effect belongs to the LoRA."""
    if result["engine"] != "lora":
        raise ValueError("Term removal only applies to the cross-domain model")
    seen = set()
    for side in result["evidence"].values():
        for e in side:
            index = s["columns"].index(e["key"])
            seen.add(index)
            raw = changes[index]
            match = check(result["label_margin"], raw, e["effect"])
            p = calibrated(raw, cal, result["prior"])
            e["ablation"] = dict(
                margin_without=raw,
                without=p,
                effect=result["label_margin"] - raw,
                probability_change=result["probability"] - p,
                status=match,
                description=MESSAGES[match],
            )
    if set(changes) != seen:
        raise ValueError("Unmatched intervention")
    result["evidence_note"] = (
        "正负贡献来自训练集上的分箱模型。移除一项后，保留其他项，重新生成指标表和预测。"
        "标为反向或变化小的项目仅作统计对照。改表不能证明现实中的创作过程。"
    )
    return result


def intervene(model, codec, d, ref, x, codes, device):
    tests = tasks(ref, x, codes)
    if not tests:
        return {}
    predictions = predict(model, codec, d, list(tests.values()), device, 8)
    return {k: y["margin"] for k, y in zip(tests, predictions, strict=True)}


def dependencies(d):
    return dict(
        version=VERSION,
        method=METHOD,
        main=sha256(RESULTS / "decoder" / (d + ".json")),
        adapter=sha256(ADAPTER / "adapter_model.safetensors"),
        reference=sha256(ARTIFACTS / "reference" / (d + ".json")),
        schema=schema(d)["sha256"],
    )


def path(d):
    return CACHE / (d + ".jsonl.gz")


def outputs(d):
    meta = load_json(CACHE / (d + ".json"))
    if meta["input"] != dependencies(d) or sha256(path(d)) != meta["sha256"]:
        raise ValueError("Saved interventions do not match study")
    return {r["id"]: r for r in read(path(d))}


def saved(d, x):
    record = outputs(d)[uid(VERSION, d, x)]
    return {j: raw for j, raw in record["without"]}


def compute(model, codec, device, d, batch):
    meta = dependencies(d)
    info = CACHE / (d + ".json")
    if info.is_file() and path(d).exists() and load_json(info)["input"] == meta:
        if load_json(info)["sha256"] == sha256(path(d)):
            print("cached", d, flush=True)
            return
    start = time.monotonic()
    original = replay(d)
    ref = load_json(ARTIFACTS / "reference" / (d + ".json"))["reference"]
    test = {uid(VERSION, d, x): x for r in matrix(d, ["test"]) for x in r["x"]}
    keys = sorted(test)
    root = Path("work") / "influence" / uid(meta) / d

    def records():
        for i in range(0, len(keys), 768):
            dest = root / f"{i}.jsonl.gz"
            subset = keys[i : i + 768]
            if not dest.exists():
                todo = {}
                jobs = []

                def add(q):
                    k = hashlib.sha256(dump(q).encode()).hexdigest()
                    todo.setdefault(k, q)
                    return k

                for k in subset:
                    x = test[k]
                    trials = tasks(ref, x, original[k]["codes"])
                    jobs.append((k, add(table(ref, x)), [(j, add(v)) for j, v in trials.items()]))
                responses = predict(model, codec, d, list(todo.values()), device, batch)
                scores = dict(zip(todo, responses, strict=True))
                write(
                    dest,
                    (
                        dict(
                            id=k,
                            repeat=scores[t]["margin"],
                            repeat_codes=scores[t]["codes"],
                            without=[[j, scores[v]["margin"]] for j, v in tests],
                        )
                        for k, t, tests in jobs
                    ),
                )
            for k, r in zip(subset, read(dest), strict=True):
                if r["id"] != k:
                    raise ValueError("Stale influence cache")
                yield r
            print("influence", d, i + len(subset), len(test), round(time.monotonic() - start, 1), flush=True)

    write(path(d), records())
    save_json(info, dict(input=meta, sha256=sha256(path(d)), distinct=len(test)))


def summarize(d):
    original = replay(d)
    data = outputs(d)
    ref = load_json(ARTIFACTS / "reference" / (d + ".json"))["reference"]
    cals = load_json(ARTIFACTS / "calibration" / (d + ".json"))["lora"]
    counter = Counter()
    directions = {"positive": Counter(), "negative": Counter()}
    used = set()
    changes = []
    for row in matrix(d, ["test"]):
        for x in row["x"]:
            key = uid(VERSION, d, x)
            used.add(key)
            r = data[key]
            anchor = original[key]
            counts = Counter()
            expected = tasks(ref, x, anchor["codes"])
            if list(expected) != [j for j, z in r["without"]]:
                raise ValueError("Wrong analyzed term")
            cols = {j: v for j, q, v in table(ref, x)["cells"]}
            z = anchor["margin"]
            changes.append(abs(r["repeat"] - z))
            counter["materials"] += 1
            counter["repeat_changed_codes"] += int(anchor["codes"] != r["repeat_codes"])
            counter["repeat_over_threshold"] += int(changes[-1] >= MIN_CHANGE)
            for j, without in r["without"]:
                status = check(z, without, cols[j])
                counts[status] += 1
                directions["positive" if cols[j] > 0 else "negative"][status] += 1
                counter["delta_p_sum"] += abs(calibrated(z, cals) - calibrated(without, cals))
            counter.update(counts)
            counter["terms"] += sum(counts.values())
            counter["any_opposite"] += int(counts["opposite"] > 0)
            counter["all_consistent"] += int(counts["consistent"] > 0 and len(counts) == 1)
            counter["no_terms"] += int(not counts)
    if set(data) != used:
        raise ValueError("Extra influence inputs")
    return dict(
        counts=dict(counter),
        sign={k: dict(v) for k, v in directions.items()},
        largest_repeat_delta=max(changes),
        mean_repeat_delta=sum(changes) / len(changes),
    )


def summary():
    from .catalog import CORE

    details = {d: summarize(d) for d in DOMAINS}
    core = sum((Counter(details[d]["counts"]) for d in CORE), Counter())
    save_json(
        RESULTS / "influence.json", dict(domains=details, primary_counts=dict(core), min_change=MIN_CHANGE)
    )
    print("listed", core)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["infer", "summary"])
    p.add_argument("domains", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if a.stage == "summary":
        summary()
    else:
        import torch

        torch.set_num_threads(4)
        m, tok = load_adapter(a.base, a.device)
        codec = Codec(tok)
        for d in a.domains or DOMAINS:
            compute(m, codec, a.device, d, a.batch)
