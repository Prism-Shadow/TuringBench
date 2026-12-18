"""Prepare archive-qualified held-out texts and score them independently of the old reader."""

from __future__ import annotations

import argparse
import os
import time

from . import archive_set as arc
from . import segments, short_inputs
from .catalog import DATA, RESULTS, load_json, save_json, schema, sha256, vector
from .classify import observed_language
from .common import read
from .writing import features

WORK = arc.SCRATCH / "evaluation"
LEGACY = "copywriting"
CONTROL = arc.CACHE / "original-adapter"
HOLDOUT = ("test", "external")
ALTERNATES = ("glm9", "ministral14", "qwen9")


def additional(d):
    data = arc.path(DATA / "challenge", d)
    info = load_json(DATA / "challenge/index.json")[d]
    if sha256(data) != info["sha256"] or schema(d)["sha256"] != info["measurement_sha256"]:
        raise ValueError("Different task measurements")
    return {r["case"]: r for r in read(data)}


def texts(d):
    from .catalog import STUDIES
    from .challenge_pack import PRIVATE

    if sha256(PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
        raise ValueError("Different generator file")
    extras = {r["case"]: r for r in read(PRIVATE) if r["domain"] == d}
    expected = additional(d)
    pool = {q["case"]: q for q in arc.selected(d) if q["split"] != "train"}
    source = next(s for s in arc.SOURCES if d in STUDIES[s])
    for r in read(arc.SCRATCH / "work" / (source + ".jsonl.gz")):
        c = r["case"]
        if r["domain"] != d or c not in pool:
            continue
        row = pool.pop(c)
        if any(row[k] != r[k] for k in ("group", "split", "lang")):
            raise ValueError("Different private case")
        values = {k: r[k] for k in ("human", "ai")}
        x = dict(zip(("human", "ai"), row["x"], strict=True))
        if row["split"] in HOLDOUT:
            extra, other = extras.pop(c), expected.pop(c)
            for item in (extra, other):
                if any(item[k] != row[k] for k in ("group", "split", "lang")):
                    raise ValueError("Different held-out task")
            if extra["ai"] != values["ai"] or (d != LEGACY and extra["human"] != values["human"]):
                raise ValueError("Different prompt pair")
            if set(extra["variants"]) != set(other["x"]) or set(other["x"]) - set(ALTERNATES):
                raise ValueError("Unexpected extra answers")
            values.update(extra["variants"])
            x.update(other["x"])
        yield row, values, x
    if pool:
        raise ValueError("Missing reader input")


def deps(d):
    return dict(
        experiment=arc.VERSION,
        reader=segments.VERSION,
        selection=sha256(arc.SELECTION),
        domain=d,
        tasks=sha256(arc.path(DATA / "challenge", d)),
        base_measurements=schema(d)["sha256"],
    )


def adapter(legacy):
    return segments.ADAPTER if legacy else arc.ADAPTER


def signature(d, legacy=False):
    if legacy and d != LEGACY:
        raise ValueError("Only the original product wording needs a new paired baseline")
    return dict(**deps(d), model=sha256(adapter(legacy) / "adapter_model.safetensors"))


def prepare(d):
    from .fragments import tokenizer

    started = time.monotonic()
    tok = tokenizer()
    columns = schema(d)["columns"]
    queries = {}
    out = []

    def register(q):
        key = segments.key(d, q)
        v = dict(domain=d, query=q)
        if queries.setdefault(key, v) != v:
            raise ValueError("Repeated key mapped to different inputs")
        return key

    for row, values, x in texts(d):
        for side, t in values.items():
            if vector(columns, features(t)) != x[side]:
                raise ValueError("Private reader input differs from public observations")
            prob = segments.segment(t, tok)
            n = len(prob["parts"])
            q = dict(query=register(prob), lang=observed_language(t), parts=n, clipped=prob["clipped"])
            if row["split"] in HOLDOUT:
                q["queries"] = [register(segments.drop(prob, j)) for j in range(n)] if n > 1 else []
            out.append(dict(case=row["case"], y=side, views=dict(native=q)))
    short_inputs.publish_tasks(d, WORK / d, queries, out, deps(d), started)


def bind(d, legacy):
    """Include the exact adapter digest in the cache key, even if inputs preceded training."""
    path = WORK / d / "meta.json"
    meta = load_json(path)
    source = meta["deps"].copy()
    source.pop("model", None)
    if source != deps(d):
        raise ValueError("Prepared for a different historical selection")
    meta["deps"] = signature(d, legacy)
    save_json(path, meta)
    return meta["deps"]


def outputs(d, legacy=False):
    data = short_inputs.inputs(d, CONTROL if legacy else arc.CACHE, signature(d, legacy))
    return {k: v["native"] for k, v in data.items()}


def infer(domains, device="cuda", batch=48, legacy=False):
    import torch

    from .decoder import load_adapter
    from .direct import PassageCodec

    torch.set_num_threads(4)
    model, tok = load_adapter(None, device, adapter(legacy))
    codec = PassageCodec(tok)
    for d in domains:
        short_inputs.score(
            d, model, codec, device, batch, WORK, CONTROL if legacy else arc.CACHE, bind(d, legacy)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "infer", "control"))
    p.add_argument("domains", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    domains = a.domains or ([LEGACY] if a.stage == "control" else arc.DOMAINS)
    if set(domains) - set(arc.DOMAINS) or a.stage == "control" and domains != [LEGACY]:
        p.error("Unsupported domain for this stage")
    if a.stage == "prepare":
        for d in domains:
            prepare(d)
    else:
        infer(domains, a.device, a.batch, a.stage == "control")
