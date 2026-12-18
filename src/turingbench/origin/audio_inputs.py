"""Factorial perturbations of byte-matched, historical human speech only."""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp

import numpy as np

from . import speech
from . import voice_archive as archive
from . import voice_inputs as original
from .catalog import RESULTS, load_json, save_json, sha256
from .common import read, write

WORK = archive.WORK / "processing"
VERSION = "pcm-controls-v2"
MEASURES = original.DEST / "human-variants.jsonl.gz"
META = RESULTS / "voice-variants.json"
SWITCHES = ("length", "gain", "round")
CONDITIONS = tuple(map("".join, itertools.product("01", repeat=3)))
ORIGINALS = {"000": "native", "111": "matched", "narrow": "narrow"}
NEW = tuple(c for c in CONDITIONS if c not in ORIGINALS)
MANIPULATION = "initial_zero"
TARGET = "exact_zero"


def process(x, length, key):
    if key not in CONDITIONS or not 1 <= length <= len(x):
        raise ValueError("Invalid PCM intervention")
    if key == "000":
        return x
    v = np.asarray(x[:length] if key[0] == "1" else x, dtype=np.float64)
    if key[1] == "1":
        v = v * (0.95 / np.max(np.abs(v)))
    if key[2] == "1":
        # PCM zero is unsigned in effect. A retained floating -0.0 would change sign-bit crossings.
        pcm = np.clip(np.rint(v * 32768), -32768, 32767).astype(np.int16)
        return pcm.astype(np.float32) / 32768
    return v.astype(np.float32)


def trimmed(raw):
    # ceil(n * 16000 / 24000) for the same truncation and polyphase resampling as the main task.
    return (min(30 * 24000, min(n for n, _ in raw.values())) * 2 + 2) // 3


def generate(b):
    entries = original.directory()
    offset = archive.base_offset(entries, b, "gt")
    with b.path("gt").open("rb") as stream:
        for i, record in zip(range(b.start, b.end), read(b.cached()), strict=True):
            entry = entries["gt"][i]
            if record["case"] != archive.case(archive.key(entry)) or "error" in record:
                raise ValueError("Not the same historical item")
            data = archive.fetch(stream, offset, entry)
            x = speech.load_audio(data)
            n = trimmed(record["raw"])
            if not 0 < n <= len(x):
                raise ValueError("Invalid length")
            items = {}
            for k in CONDITIONS:
                if n == len(x) and k[0] == "1":
                    items[k] = items["0" + k[1:]]
                else:
                    items[k] = original.extract(process(x, n, k))
            for key in ("000", "111"):
                if items[key] != record["x"][ORIGINALS[key]]["gt"]:
                    raise ValueError("Mismatch to historical audio processing")
            yield dict(
                case=record["case"],
                x={k: items[k] for k in NEW},
                shortened=n < len(x),
                clipped=bool(np.any((x > 32767 / 32768) | (x < -1))),
            )


def calculate(b):
    name = WORK / b.cached().name
    receipt = name.with_suffix(".receipt.json")
    stamp = dict(source=sha256(b.path("gt")), original=sha256(b.cached()), version=VERSION)
    if not (name.exists() and receipt.exists() and load_json(receipt) == dict(**stamp, data=sha256(name))):
        write(name, generate(b))
        save_json(receipt, dict(**stamp, data=sha256(name)))
    return name, b.end - b.start


def join(base, extra):
    for r, v in zip(base, extra, strict=True):
        if v["case"] != r["case"] or r["source"] != "bytes" or r["year"] >= 2022:
            raise ValueError("Unmatched or unverified historical comparisons")
        if set(v["x"]) != set(NEW) or any(len(a) != len(original.columns()) for a in v["x"].values()):
            raise ValueError("Missing perturbation")
        yield v


def prepare(workers):
    WORK.mkdir(parents=True, exist_ok=True)
    blocks = archive.selected(original.directory())
    count = 0
    names = []
    with mp.Pool(workers) as pool:
        for name, n in pool.imap(calculate, blocks):
            count += n
            names.append(name)
            print("human controls", count, flush=True)
    output = itertools.chain.from_iterable(read(name) for name in names)
    write(MEASURES, join(original.rows(), output))
    stats = dict(
        n=count,
        sources=sha256(original.INDEX),
        version=VERSION,
        measurements=sha256(MEASURES),
        shortened=0,
        clipped=0,
        columns=original.columns(),
        order=SWITCHES,
        keys=NEW,
    )
    for r in read(MEASURES):
        for k in ("shortened", "clipped"):
            stats[k] += int(r[k])
    save_json(META, stats)


def with_original_zeros(rows):
    ix = original.columns().index(TARGET)
    x = list(rows["111"])
    x[ix] = rows["000"][ix]
    return x


def rows(history):
    cfg = load_json(META)
    if (
        cfg["version"] != VERSION
        or cfg["sources"] != sha256(original.INDEX)
        or cfg["measurements"] != sha256(MEASURES)
        or cfg["columns"] != original.columns()
        or cfg["keys"] != list(NEW)
        or cfg["order"] != list(SWITCHES)
        or cfg["n"] != len(history)
    ):
        raise ValueError("Invalid human PCM variants")
    for r, v in zip(history, join(history, read(MEASURES)), strict=True):
        cells = {k: r["x"][view]["gt"] for k, view in ORIGINALS.items()}
        cells.update(v["x"])
        cells[MANIPULATION] = with_original_zeros(cells)
        yield dict(case=r["case"], group=r["group"], x=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    prepare(p.parse_args().workers)
