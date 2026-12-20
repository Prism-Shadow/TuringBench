"""Score original-length WMT21 Chinese translations with the frozen direct reader. Private text cache."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import news_translation as wmt
from . import segments, short_inputs
from .catalog import sha256

WORK = Path("work/news-translation")
CACHE = wmt.OUT / "cache"
VERSION = "news-translation-1"
CHUNKS = 6


def label(shard):
    if shard not in range(CHUNKS):
        raise ValueError("Unexpected WMT shard")
    return f"news-translation-{shard:02d}"


def chunk(c):
    return int(c[:12], 16) % CHUNKS


def signature(shard):
    return dict(
        data=sha256(wmt.INDEX),
        reader=segments.VERSION,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        experiment=VERSION,
        shards=CHUNKS,
        shard=shard,
    )


def prepare():
    from .fragments import tokenizer

    tok = tokenizer()
    data = {r["case"]: r for r in wmt.checked()}
    raw = list(wmt.items())
    for shard in range(CHUNKS):
        name = label(shard)
        start = time.monotonic()
        queries = {}
        inputs = []

        def register(domain, prob):
            key = segments.key(domain, prob)
            entry = dict(query=prob, domain=domain)
            if queries.setdefault(key, entry) != entry:
                raise ValueError("Different prompts share an identifier")
            return key

        for c, g, _, outputs in raw:
            if chunk(c) != shard:
                continue
            r = data.pop(c)
            if r["group"] != g or set(r["outputs"]) != set(outputs):
                raise ValueError("Different WMT article or versions")
            for k, value in outputs.items():
                item, x = short_inputs.record(value, wmt.DOMAIN, tok, register, True)
                if x != r["outputs"][k]["x"]:
                    raise ValueError("Inconsistent measurements")
                inputs.append(dict(case=c, y=k, views=dict(native=item)))
        short_inputs.publish_tasks(name, WORK / name, queries, inputs, signature(shard), start)
    if data:
        raise ValueError("Omitted translations")


def outputs():
    for shard in range(CHUNKS):
        readings = short_inputs.inputs(label(shard), CACHE, signature(shard))
        for (c, k), views in readings.items():
            if chunk(c) != shard or set(views) != {"native"}:
                raise ValueError("Wrong WMT source or view")
            yield (c, k), views["native"]


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    for shard in range(CHUNKS):
        short_inputs.score(label(shard), model, codec, device, batch, WORK, CACHE, signature(shard))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "infer"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        infer(args.device, args.batch)
