"""Run the trained adapter once per distinct input. Retain a label-free replay cache for auditing."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from .catalog import (
    ARTIFACTS,
    DATA,
    DOMAINS,
    RESULTS,
    SINGLE,
    load_json,
    matrix,
    save_json,
    sha256,
)
from .common import read, uid, write
from .decoder import ADAPTER, Codec, load_adapter, predict
from .evidence import VERSION, table

CACHE = RESULTS / "decoder"


def additional(d):
    return list(read(DATA / f"{SINGLE[d]}.jsonl.gz")) if d in SINGLE else []


def vectors(pairs, singles):
    for r in pairs:
        yield from r["x"]
        yield from r.get("other", {}).values()
        for pair in r.get("stress", {}).values():
            yield from pair
    for r in singles:
        yield r["x"]


def index(d, pairs, singles):
    return {tuple(x): uid(VERSION, d, x) for x in vectors(pairs, singles)}


def evaluate(d, model, codec, device, batch, adapter_sha):
    path = CACHE / f"{d}.jsonl.gz"
    info = CACHE / f"{d}.json"
    ref_file = ARTIFACTS / "reference" / f"{d}.json"
    refs = load_json(ref_file)
    sources = {
        "reference_sha256": sha256(ref_file),
        "adapter_sha256": adapter_sha,
        "version": VERSION,
        "schema_sha256": sha256(DATA / "schema" / f"{d}.json"),
    }
    if path.exists() and info.exists():
        old = load_json(info)
        if all(old.get(k) == v for k, v in sources.items()) and sha256(path) == old["sha256"]:
            print(d, "cached", old["n"], flush=True)
            return
    pairs = matrix(d, ["dev", "cal", "test", "external"])
    keys = index(d, pairs, additional(d))
    del pairs
    records = sorted((key, x) for x, key in keys.items())
    if len({k for k, _ in records}) != len(records):
        raise ValueError("Input key collision")
    start = time.perf_counter()
    root = Path("work") / "eval-cache" / uid(sources) / d
    root.mkdir(parents=True, exist_ok=True)

    def infer():
        for i in range(0, len(records), 4096):
            subset = records[i : i + 4096]
            part = root / f"{i}.jsonl.gz"
            if not part.exists():
                requests = [table(refs["reference"], x) for _, x in subset]
                out = predict(model, codec, d, requests, device, batch)
                write(part, (dict(id=k, **v) for (k, _), v in zip(subset, out, strict=True)))
            for (k, _), v in zip(subset, read(part), strict=True):
                if v["id"] != k:
                    raise ValueError("Stale prediction cache")
                yield v
            print(d, i + len(subset), len(records), round(time.perf_counter() - start, 1), flush=True)

    write(path, infer())
    save_json(info, dict(**sources, sha256=sha256(path), n=len(records)))


def replay(d):
    info = load_json(CACHE / f"{d}.json")
    path = CACHE / f"{d}.jsonl.gz"
    expected = [
        (info["sha256"], path),
        (info["reference_sha256"], ARTIFACTS / "reference" / f"{d}.json"),
        (info["schema_sha256"], DATA / "schema" / f"{d}.json"),
        (info["adapter_sha256"], ADAPTER / "adapter_model.safetensors"),
    ]
    if not all(value == sha256(file) for value, file in expected):
        raise ValueError("Prediction cache does not match release")
    return {r["id"]: r for r in read(path)}


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(4)
    model, tokenizer = load_adapter(args.base, args.device)
    codec = Codec(tokenizer)
    delta = sha256(ADAPTER / "adapter_model.safetensors")
    for d in args.domains or DOMAINS:
        evaluate(d, model, codec, args.device, args.batch, delta)


if __name__ == "__main__":
    main()
