"""Reconstruct local word controls only on held-out passages. No excerpts in released files."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from . import challenge_eval, challenge_pack, segments, short_inputs, writing
from . import word_checks as wc
from .catalog import RESULTS, load_json, schema, sha256, vector
from .common import read
from .peers import MIN_GROUPS, MIN_PAIRS, MIN_UNITS

BASE = Path("work/word-checks")
CACHE = RESULTS / "word-checks"
PANELS = tuple(sorted(writing.TEXT_DOMAINS))
SIDES = challenge_pack.SIDES


def signature(d):
    return dict(
        version=wc.TAG,
        direct=segments.VERSION,
        threshold=segments.MIN_CHANGE,
        cut=wc.FLOOR,
        categories={k: s.pattern for k, s in wc.RULES.items()},
        peers=[MIN_PAIRS, MIN_GROUPS, MIN_UNITS],
        source=challenge_eval.data_id(d, "direct"),
        archive=sha256(RESULTS / "challenge-inputs.json"),
    )


def select(d):
    return [r for r in challenge_eval.records(d) if r["split"] == "test"]


def prepare(d, tok):
    started = time.monotonic()
    expected = {r["case"]: r for r in select(d)}
    cols = schema(d)["columns"]
    jobs = {}
    rows = []

    def register(problem):
        key = segments.key(d, problem)
        jobs[key] = dict(domain=d, query=problem)
        return key

    n = 0
    for raw in read(challenge_pack.PRIVATE):
        if raw["split"] != "test" or raw["domain"] != d:
            continue
        case = raw["case"]
        record = expected.pop(case)
        if raw["group"] != record["group"]:
            raise ValueError("Changed study group")
        texts = challenge_pack.values(raw)
        if set(texts) != set(SIDES) or set(record["x"]) != set(SIDES):
            raise ValueError("Incomplete comparison")
        for side in SIDES:
            text = texts[side]
            x = record["x"][side]
            if vector(cols, writing.features(text)) != x:
                raise ValueError("Text measurements differ")
            current = segments.segment(text, tok)
            probes = wc.candidates(d, x, current)
            panel = {}
            for extra in probes:
                name = extra["meta"]["direction"]
                panel[name] = dict(
                    meta=extra["meta"],
                    query=register(current),
                    clipped=current["clipped"],
                    queries=[register(t) for t in extra["problems"]],
                )
            rows.append(dict(case=case, y=side, views=panel))
            n += len(probes)
    if expected:
        raise ValueError("Missing cases")
    print(
        d, "passages", len(rows), "with probes", sum(bool(z["views"]) for z in rows), "terms", n, flush=True
    )
    short_inputs.publish_tasks(d, BASE / d, jobs, rows, signature(d), started)


def plan(panels):
    from .fragments import tokenizer

    if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
        raise ValueError("Changed generator samples")
    tok = tokenizer()
    for d in panels:
        prepare(d, tok)
        gc.collect()


def infer(panels, device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    for d in panels:
        short_inputs.score(d, model, codec, device, batch, BASE, CACHE, signature(d))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer"])
    parser.add_argument("domains", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=36)
    args = parser.parse_args()
    domains = args.domains or PANELS
    if set(domains) - set(PANELS):
        parser.error("Unknown domain")
    if args.stage == "prepare":
        plan(domains)
    else:
        infer(domains, args.device, args.batch)
