"""The same copywriting tasks under three historically linked versions of the human answer."""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

from . import decoder, direct, evidence, segments, zh_history
from .catalog import ARTIFACTS, RESULTS, load_json, matrix, save_json, sha256, vector
from .classify import artifacts, input_flags, observed_language
from .common import RELEASE, read, uid, write
from .decision import decide
from .writing import features

D = "copywriting"
CHECKS = ("coverage", "fabric_missing", "unstated_fabric")
VERSIONS = zh_history.VARIANTS
SOURCES = (*VERSIONS, "ai")
PATH = RESULTS / "copy-archive"
INFO = RESULTS / "zh-provenance.json"


def records():
    data = {v["case"]: v for v in read(zh_history.ADS)}
    out = []
    for r in matrix(D):
        x = data.pop(r["case"])
        if x["x"]["study"] != r["x"][0] or set(x["x"]) != set(VERSIONS):
            raise ValueError("Changed primary human vector")
        if r["split"] == "test":
            for name in CHECKS:
                if x["checks"]["study"].get(name) != r["checks"].get(name, [None])[0]:
                    raise ValueError("Changed primary task measurement")
            out.append(dict(**x, group=r["group"], model=r["model"]))
            x["x"]["ai"] = r["x"][1]
            x["checks"]["ai"] = {k: v[1] for k, v in r["checks"].items() if k in CHECKS}
        elif x["checks"]:
            raise ValueError("Unexpected check on non-test input")
    if data:
        raise ValueError("Unknown product")
    return out


def inventory():
    from .lineage import match, registry

    social = load_json(RESULTS / "lccc-history.json")
    digests = {r["name"]: r["sha256"] for r in read(RELEASE / "sources/files.jsonl.gz")}
    if social["archive"] != digests["lccc-base.zip"] or social["shards"] != [
        digests[f"lccc{j}.parquet"] for j in range(2)
    ]:
        raise ValueError("Unverified dialogue archive")
    index = registry()
    for d, n in social["selected"].items():
        if sum(match(r["source"], tuple(index)) == "lccc*.parquet" for r in matrix(d)) != n:
            raise ValueError("Unverified dialogue count")
    rows = list(read(zh_history.ADS))
    held = records()

    def stats(items):
        a = Counter()
        c = []
        for r in items:
            f = r["flags"]
            for key in ("unknown", "brand", "assigned_brand", "single_clean", "attributes_same"):
                a[key] += int(bool(f[key]))
            a["both"] += int(bool(f["unknown"] and f["brand"]))
            a["neither"] += int(not (f["unknown"] or f["brand"]))
            a["n"] += 1
            if f["candidate_count"] > 1:
                c.append(f["similarity"])
        return dict(counts=a, minimum_similarity=min(r["flags"]["similarity"] for r in items), multiple=c)

    def revised(methods):
        out = Counter(methods)
        out["archive"] += out.pop("corpus")
        return out

    methods = load_json(RESULTS / "vintage.json")["methods"]["core"]
    if social["compared"] != social["equal"] or methods["corpus"] != sum(social["selected"].values()) + len(
        rows
    ):
        raise ValueError("Partial history match")
    save_json(
        INFO,
        dict(
            copywriting=dict(
                archive=digests["ad-phvm.zip"],
                records=sha256(zh_history.ADS),
                all=stats(rows),
                test=stats(held),
                member_year=2019,
            ),
            lccc=social,
            core_prior=methods,
            core_revised=revised(methods),
        ),
    )


def provenance(engine):
    adapter = segments.ADAPTER if engine == "direct" else decoder.ADAPTER
    return dict(
        version=1,
        model=sha256(adapter / "adapter_model.safetensors"),
        ref=sha256(ARTIFACTS / "reference" / (D + ".json")),
        study=sha256(zh_history.ADS),
        main=artifacts(D)[0]["sha256"],
        device="cpu",
    )


def infer(engine, threads=4, batch=24):
    import torch

    torch.set_num_threads(threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    setup = provenance(engine)
    s, ref, _, _ = artifacts(D)
    if engine == "direct":
        model, codec = direct.model_for("cpu")
    else:
        model, tok = decoder.load_adapter(device="cpu")
        codec = decoder.Codec(tok)
    human = {r["case"]: r for r in read(zh_history.TEXTS) if r["split"] == "test"}
    model_text = {
        r["case"]: r["ai"] for r in read("work/text.jsonl.gz") if r["domain"] == D and r["split"] == "test"
    }
    jobs = {}
    rows = []
    for r in records():
        texts = human.pop(r["case"])
        texts["ai"] = model_text.pop(r["case"])
        item = {}
        for k in SOURCES:
            t = texts[k]
            x = r["x"][k]
            if x != vector(s["columns"], features(t)):
                raise ValueError("Wrong private material")
            q = (
                segments.segment(t, codec.tok.backend_tokenizer)
                if engine == "direct"
                else evidence.table(ref, x)
            )
            problems = [q]
            if engine == "direct" and len(q["parts"]) > 1:
                problems.extend(segments.drop(q, j) for j in range(len(q["parts"])))
            queries = []
            for problem in problems:
                request = uid(problem)
                if jobs.setdefault(request, problem) != problem:
                    raise ValueError("Cache key collision")
                queries.append(request)
            item[k] = dict(lang=observed_language(t), queries=queries)
        rows.append((r["case"], item))
    if human or model_text:
        raise ValueError("Unexpected text")
    ordered = sorted(jobs)
    estimates = {}
    since = time.monotonic()
    cache = Path("work/copy-cache") / uid(setup, ordered, threads, batch)
    for i in range(0, len(jobs), 384):
        keys = ordered[i : i + 384]
        p = cache / (str(i) + ".jsonl.gz")
        if not p.exists():
            out = decoder.predict(model, codec, D, [jobs[k] for k in keys], "cpu", batch)
            write(p, (dict(key=k, **r) for k, r in zip(keys, out, strict=True)))
        for k, v in zip(keys, read(p), strict=True):
            if v.pop("key") != k:
                raise ValueError("Cache key mismatch")
            estimates[k] = v
        print(engine, len(estimates), len(jobs), round(time.monotonic() - since, 1), flush=True)

    def unpack(r):
        q, *others = r["queries"]
        return dict(**estimates[q], lang=r["lang"], removed=[estimates[k]["margin"] for k in others])

    p = PATH / (engine + ".jsonl.gz")
    write(p, (dict(case=k, values={name: unpack(v) for name, v in a.items()}) for k, a in rows))
    save_json(
        PATH / (engine + ".json"),
        dict(
            deps=setup,
            sha256=sha256(p),
            threads=threads,
            batch=batch,
            prompts=len(estimates),
            cases=len(rows),
        ),
    )


def estimates(engine, rows):
    s, ref, settings, _ = artifacts(D)
    if engine == "reference":
        raw = {}
    else:
        p = PATH / (engine + ".jsonl.gz")
        meta = load_json(PATH / (engine + ".json"))
        if meta["sha256"] != sha256(p) or meta["deps"] != provenance(engine):
            raise ValueError("Stale archive scores")
        raw = {v["case"]: v["values"] for v in read(p)}
    cal = (
        load_json(ARTIFACTS / "direct-calibration" / (D + ".json"))["direct"]
        if engine == "direct"
        else settings[engine]
    )
    checked = {}
    for r in rows:
        item = {}
        saved = raw.pop(r["case"]) if engine != "reference" else None
        for k in SOURCES:
            x = r["x"][k]
            if saved:
                entry = saved[k]
                z = entry["margin"]
                lang = entry["lang"]
            else:
                z = evidence.score(ref, x)
                lang = "zh"
            p = evidence.calibrated(z, cal)
            flags = input_flags(x, s, ref, settings, lang=lang)
            if engine == "direct":
                flags += segments.support_flags(segments.checks(entry["codes"], z, entry["removed"]), p)
            item[k] = (p, decide(cal, p, p, flags)[0])
        checked[r["case"]] = item
    if raw:
        raise ValueError("Missing test example")
    return cal, checked


def summary():
    from collections import defaultdict

    from threadpoolctl import threadpool_limits

    from . import review_metrics
    from .metrics import paired

    rows = records()
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        flags = r["flags"]
        groups["masked" if flags["brand"] or flags["unknown"] else "no_masks"].append(r)
        groups["same_attributes" if flags["attributes_same"] else "different_attributes"].append(r)
    lookup = {e: estimates(e, rows) for e in ("reference", "lora", "direct")}
    out = {}

    def part(subset):
        result = {}
        for version in VERSIONS:
            by_engine = {}
            for engine, (cal, cache) in lookup.items():
                records_subset = [cache[r["case"]] for r in subset]
                y = [0, 1] * len(subset)
                ids = [r["group"] for r in subset for _ in range(2)]
                p, labels = zip(*(q[z] for q in records_subset for z in (version, "ai")), strict=True)
                report, _ = review_metrics.assess(y, list(p), ids, cal["high"], list(labels), 1000)
                if version != "study":
                    before = [q[z][1] for q in records_subset for z in ("study", "ai")]
                    report["change"], _ = review_metrics.compare(y, list(labels), before, ids)
                    report["human_new_signal"] = sum(
                        q[version][1] == "model" and q["study"][1] != "model" for q in records_subset
                    )
                    report["human_lost_signal"] = sum(
                        q[version][1] != "model" and q["study"][1] == "model" for q in records_subset
                    )
                by_engine[engine] = report
            checks = {}
            for name in CHECKS:
                valid = [r for r in subset if all(name in r["checks"][k] for k in (version, "ai"))]
                if not valid:
                    continue
                checks[name] = paired(
                    [r["group"] for r in valid],
                    [r["checks"][version][name] for r in valid],
                    [r["checks"]["ai"][name] for r in valid],
                    "copy-history-" + name,
                    tests=False,
                )
            result[version] = dict(checks=checks, scores=by_engine)
        return result

    with threadpool_limits(limits=1):
        for k, subset in sorted(groups.items()):
            out[k] = dict(pairs=len(subset), conditions=part(subset))
            print(k, len(subset), flush=True)
    save_json(PATH / "summary.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("inventory", "lora", "direct", "summary"))
    a = p.parse_args()
    if a.step == "inventory":
        inventory()
    elif a.step == "summary":
        summary()
    else:
        infer(a.step)
