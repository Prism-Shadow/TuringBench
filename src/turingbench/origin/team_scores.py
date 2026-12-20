"""Uniform inference for all historical team views. Do not supply the seat or policy to the reader."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import decoder, evidence, teams
from .catalog import ARTIFACTS, load_json, save_json, schema, sha256
from .common import read, uid, write

DOMAIN = teams.D
CACHE = teams.FOLDER / "readings.jsonl.gz"
META = teams.FOLDER / "readings.json"
REF = ARTIFACTS / "reference" / (DOMAIN + ".json")
CHUNK = 256


def sources():
    return dict(
        data=sha256(teams.DATASET),
        version=evidence.VERSION,
        reference=sha256(REF),
        adapter=sha256(decoder.ADAPTER / "adapter_model.safetensors"),
        domain=schema(DOMAIN)["sha256"],
    )


def key(x):
    return uid(evidence.VERSION, DOMAIN, x)


def queries():
    needed = {}
    for row in read(teams.DATASET):
        for pair in row["signals"].values():
            for x in pair:
                k = key(x)
                if needed.setdefault(k, x) != x:
                    raise ValueError("Input collision")
    return sorted(needed.items())


def infer(device, batch):
    run(device, batch, queries(), sources(), CACHE, META)


def run(device, batch, records, meta, cache, stamp):
    import torch

    torch.set_num_threads(4)
    model, tok = decoder.load_adapter(device=device)
    codec = decoder.Codec(tok)
    params = load_json(REF)["reference"]
    root = Path("work/teams") / uid(meta, device, batch)
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def evaluate():
        for i in range(0, len(records), CHUNK):
            part = records[i : i + CHUNK]
            path = root / f"{i}.jsonl.gz"
            if not path.exists():
                tables = [evidence.table(params, x) for k, x in part]
                out = decoder.predict(model, codec, DOMAIN, tables, device, batch)
                write(path, (dict(id=k, **z) for (k, _), z in zip(part, out, strict=True)))
            for (k, x), z in zip(part, read(path), strict=True):
                if z["id"] != k:
                    raise ValueError("Different input")
                yield z
            print("teams", i + len(part), len(records), round(time.monotonic() - start, 2), flush=True)

    write(cache, evaluate())
    save_json(stamp, dict(sources=meta, sha256=sha256(cache), n=len(records), device=device, batch=batch))


def replay():
    meta = load_json(META)
    if meta["sources"] != sources() or meta["sha256"] != sha256(CACHE):
        raise ValueError("Stale team predictions")
    rows = {z["id"]: z for z in read(CACHE)}
    if len(rows) != meta["n"] or set(rows) != {x[0] for x in queries()}:
        raise ValueError("Missing predictions")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    infer(args.device, args.batch)
