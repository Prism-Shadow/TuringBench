"""Construct and score the additional text variants. No source tokens in the public cache."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

from . import segments, writing
from . import short_text as short
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .classify import artifacts, input_flags, observed_language
from .common import read, uid, write
from .decoder import predict

WORK = Path("work/short-text")
CACHE = RESULTS / "short-cache"
ROUTES = DATA / "automatic-text.jsonl.gz"
CHUNK = 2048


def routes():
    return {(r["case"], int(r["side"] == "ai")): r for r in read(ROUTES)}


def fingerprint(d):
    return dict(
        version=short.VERSION,
        reader=segments.VERSION,
        features=schema(d)["sha256"],
        routes=sha256(ROUTES),
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        primary=sha256(RESULTS / "direct-cache" / f"{d}.jsonl.gz"),
    )


def record(text, d, tokenizer, register, verify, reference=None):
    """Register and deduplicate model queries, retaining only observable review metadata."""
    s, ref, settings, _ = artifacts(d)
    x = vector(s["columns"], writing.features(text))
    problem = segments.segment(text, tokenizer)
    num = len(problem["parts"])
    desc = short.describe(text)
    if x[s["columns"].index("units")] != desc[0]:
        raise ValueError("Length differs from official representation")
    item = dict(
        desc=desc,
        flags=input_flags(x, s, ref, settings, lang=observed_language(text)),
        clipped=problem["clipped"],
        parts=num,
    )
    if reference is not None:
        if num != reference["parts"] or problem["clipped"] != reference["clipped"]:
            raise ValueError("Inconsistent direct reading")
        for k in ("codes", "margin"):
            item[k] = reference[k]
    else:
        item["query"] = register(d, problem)
    if verify:
        if reference is not None and "removed" in reference:
            item["removed"] = reference["removed"]
        else:
            item["queries"] = [register(d, segments.drop(problem, j)) for j in range(num)] if num > 1 else []
    return item, x


def observations(r, y, route):
    raw = [r["human"], r["ai"]]
    text = raw[y]
    views = short.versions(text)
    if r["split"] != "cal":
        n = min(48, *(len(writing.TOKEN.findall(t)) for t in raw))
        if n < 1:
            raise ValueError("Empty pair")
        views["equal"] = writing.prefix(text, n)
    for k, t in views.items():
        yield k, t, r["domain"]
    if route and route["predicted"] in writing.TEXT_DOMAINS:
        yield "auto", text, route["predicted"]


def prepare(d):
    from .direct_eval import replay
    from .fragments import pairs, tokenizer

    if d not in writing.TEXT_DOMAINS:
        raise ValueError("Unknown direct domain")
    started = time.monotonic()
    auto = routes()
    reference = replay(d)
    todo = {r["case"]: r for r in matrix(d, ("cal", "test", "external"))}
    tok = tokenizer()
    tasks = {}
    out = []

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    for r in pairs(d):
        split = r["split"]
        if split not in ("cal", "test", "external"):
            continue
        c = r["case"]
        original = todo.pop(c)
        orig = reference[c]
        if original["group"] != r["group"] or original["split"] != split:
            raise ValueError("Unexpected group or partition")
        for y in (0, 1):
            route = auto[c, y] if split != "cal" else None
            if route and (route["domain"] != d or route["split"] != split):
                raise ValueError("Inconsistent automatic domain")
            seen = {}
            entries = {}
            for k, text, domain in observations(r, y, route):
                cached = None
                if k == "native":
                    cached = orig["x"][y]
                if k in ("equal", "stripped") and k in orig.get("stress", {}):
                    cached = orig["stress"][k][y]
                # Keep exact original scores for all three legacy conditions, even when
                # padding differences between runs caused tiny changes in a tied score.
                if (domain, text) in seen and cached is None:
                    entries[k] = seen[domain, text]
                    continue
                v, x = record(text, domain, tok, register, split != "cal", cached)
                if k == "native" and x != original["x"][y]:
                    raise ValueError("Mismatched original passage")
                entries[k] = v
                seen.setdefault((domain, text), k)
            out.append(dict(case=c, y=y, views=entries))
    if todo:
        raise ValueError("Missing cases")
    args = fingerprint(d)
    publish_tasks(d, WORK / d, tasks, out, args, started)


def publish_tasks(d, private, tasks, out, args, started):
    write(private / "tasks.jsonl.gz", (dict(key=k, **v) for k, v in sorted(tasks.items())))
    write(private / "inputs.jsonl.gz", sorted(out, key=lambda v: (v["case"], v["y"])))
    save_json(
        private / "meta.json",
        dict(
            deps=args,
            inputs=sha256(private / "inputs.jsonl.gz"),
            tasks=sha256(private / "tasks.jsonl.gz"),
            samples=len(out),
            queries=len(tasks),
        ),
    )
    print("prepared", d, len(out), len(tasks), round(time.monotonic() - started, 1), flush=True)


def score(d, model, codec, device, batch, private=WORK, public=CACHE, signature=None):
    started = time.monotonic()
    src = private / d
    meta = load_json(src / "meta.json")
    if meta["deps"] != (signature or fingerprint(d)) or any(
        sha256(src / (k + ".jsonl.gz")) != meta[k] for k in ("tasks", "inputs")
    ):
        raise ValueError("Stale private inputs")
    jobs = defaultdict(dict)
    for r in read(src / "tasks.jsonl.gz"):
        actual = r["domain"]
        if segments.key(actual, r["query"]) != r["key"]:
            raise ValueError("Stale prompt")
        jobs[actual][r["key"]] = r["query"]
    cache = {}
    root = src / uid(meta, device, batch)
    for actual, requests in sorted(jobs.items()):
        keys = sorted(requests)
        for start in range(0, len(keys), CHUNK):
            subset = keys[start : start + CHUNK]
            path = root / f"{actual}-{start}.jsonl.gz"
            if not path.exists():
                preds = predict(model, codec, actual, [requests[k] for k in subset], device, batch)
                write(path, (dict(key=k, **v) for k, v in zip(subset, preds, strict=True)))
            for k, answer in zip(subset, read(path), strict=True):
                if k != answer["key"]:
                    raise ValueError("Cached scores out of order")
                cache[k] = answer
            if actual == d or d not in writing.TEXT_DOMAINS:
                print(
                    d,
                    "decoded",
                    len(cache),
                    meta["queries"],
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    if len(cache) != meta["queries"]:
        raise ValueError("Incomplete review cache")

    def release():
        for r in read(src / "inputs.jsonl.gz"):
            for q in r["views"].values():
                if isinstance(q, str):
                    continue
                if "query" in q:
                    scores = cache[q.pop("query")]
                    q.update(codes=scores["codes"], margin=scores["margin"])
                if "queries" in q:
                    q["removed"] = [cache[k]["margin"] for k in q.pop("queries")]
            yield r

    dest = public / f"{d}.jsonl.gz"
    write(dest, release())
    save_json(public / f"{d}.json", dict(info=meta, sha256=sha256(dest)))
    print("review", d, len(cache), round(time.monotonic() - started, 1), flush=True)


def inputs(d, public=CACHE, signature=None):
    dest = public / f"{d}.jsonl.gz"
    meta = load_json(public / f"{d}.json")
    if meta["info"]["deps"] != (signature or fingerprint(d)) or meta["sha256"] != sha256(dest):
        raise ValueError("Stale public scores")
    out = {}
    for r in read(dest):
        c = r["case"], r["y"]
        if c in out:
            raise ValueError("Duplicate passage")
        record = r["views"]
        for k, item in list(record.items()):
            if isinstance(item, str):
                record[k] = record[item]
        out[c] = record
    if len(out) != meta["info"]["samples"]:
        raise ValueError("Changed number of passages")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "infer"))
    p.add_argument("domains", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    domains = a.domains or sorted(writing.TEXT_DOMAINS)
    if a.stage == "prepare":
        with mp.Pool(a.workers) as pool:
            list(pool.imap_unordered(prepare, domains))
    else:
        import torch

        from .direct import model_for

        torch.set_num_threads(4)
        model, codec = model_for(a.device, a.base)
        for d in domains:
            score(d, model, codec, a.device, a.batch)
