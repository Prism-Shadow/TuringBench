"""Run the unmodified text readers on two new, independent, indexed sources."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

from . import public_text as source
from . import segments, short_inputs, short_study, writing
from .catalog import sha256
from .routes import ROUTES, text_route

TOPICS = ("edits", *source.CATEGORIES.values())
CACHE = source.REPORT / "reader"


def kind(name):
    if name not in TOPICS:
        raise ValueError("Unexpected collection")
    return "edits" if name == "edits" else "news"


def signature(name):
    return dict(
        task="public-audit-v1",
        name=name,
        reader=segments.VERSION,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        source=sha256(source.HOME / (kind(name) + ".json")),
        route=sha256(ROUTES / "text.npy"),
        settings=sha256(ROUTES / "text.json"),
    )


def prepare(name):
    from .fragments import tokenizer

    t = time.monotonic()
    tok = tokenizer()
    tasks = {}
    prepared = []

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    for r in source.records(kind(name), True):
        if r.get("topic", "edits") != name:
            continue
        for m, raw in r["texts"].items():
            views = {"native": raw}
            if name != "edits" and r["checks"][m]["units"] >= source.PREFIX:
                views["prefix"] = writing.prefix(raw, source.PREFIX)
            out = {}
            for view, value in views.items():
                p = None
                if name == "edits":
                    d = "abstract"
                else:
                    suggestion = text_route(value)[0]
                    d, p = suggestion["domain"], suggestion["probability"]
                if d not in writing.TEXT_DOMAINS:
                    raise ValueError("Unsupported route")
                item, _ = short_inputs.record(value, d, tok, register, True)
                out[view] = dict(item, domain=d, confidence=p)
            prepared.append(dict(case=r["case"], y=m, views=out))
    short_inputs.publish_tasks(name, source.WORK / name, tasks, prepared, signature(name), t)


def scored(dataset):
    profiles = ("direct", "review")
    selected = ("edits",) if dataset == "edits" else TOPICS[1:]
    scores = {}
    for tag in selected:
        scores.update(short_inputs.inputs(tag, CACHE, signature(tag)))
    for r in source.records(dataset):
        items = {}
        for m in r["checks"]:
            views = {}
            for name, v in scores.pop((r["case"], m)).items():
                if v["domain"] not in writing.TEXT_DOMAINS or len(v["codes"]) != 4:
                    raise ValueError("Bad score")
                v["results"] = {p: short_study.evaluate(p, v["domain"], v, v["confidence"]) for p in profiles}
                views[name] = v
            expected = {"native"}
            if dataset == "news" and r["checks"][m]["units"] >= source.PREFIX:
                expected.add("prefix")
            if set(views) != expected:
                raise ValueError("Missing evaluation")
            items[m] = views
        yield dict(r, items=items)
    if scores:
        raise ValueError("Extra evaluation")


def infer(names, device="cuda", base=None, batch=40):
    import torch

    from .direct import model_for

    model, codec = model_for(device, base)
    torch.set_num_threads(4)
    for name in names:
        short_inputs.score(name, model, codec, device, batch, source.WORK, CACHE, signature(name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare", "infer"))
    p.add_argument("names", nargs="*")
    p.add_argument("--base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch", type=int, default=40)
    args = p.parse_args()
    names = args.names or TOPICS
    if args.step == "prepare":
        with mp.Pool(args.workers) as pool:
            list(pool.imap_unordered(prepare, names))
    else:
        infer(names, args.device, args.base, args.batch)
