"""Measure a matched recording and its six resyntheses under identical audio histories."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache

import numpy as np

from . import speech
from . import voice_archive as arc
from .catalog import DATA, RESULTS, load_json, save_json, schema, sha256, vector
from .common import read, write

DEST = DATA / "voice"
INDEX = RESULTS / "voice-inputs.json"
HISTORIES = ("native", "matched", "narrow")
CONTROL = "human_narrow"
ACCEPTED = {"bytes", "waveform", "close"}
COLUMNS = ("lag_frames", "envelope", "band_change_db")
VERSION = "phrase-v1"


def standardized(x, n):
    """Quantize both sides, even when the input had already been stored as 16 bit PCM."""
    data = np.asarray(x[:n], dtype=np.float64)
    if len(data) != n or n < speech.RATE // 4 or not np.isfinite(data).all() or np.max(np.abs(data)) <= 1e-6:
        raise ValueError("Missing common time or energy")
    factor = 0.95 * 32768 / np.max(np.abs(data))
    return np.rint(data * factor).astype(np.int16).astype(np.float32) / 32768


def spectrogram(x):
    from scipy.fft import rfft

    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    z = frames.astype(float)
    envelope = np.maximum(-80, 10 * np.log10((z * z).mean(axis=1) + 1e-12))
    power = np.abs(rfft(z * np.hanning(400), n=512, axis=1)[:, :256]) ** 2
    # 16 uniform 500 Hz bands. Express power relative to the maximum band in this clip.
    pooled = power.reshape(len(z), 16, 16).sum(axis=2)
    db = np.maximum(-80, 10 * np.log10(pooled / np.maximum(1e-12, pooled.max()) + 1e-12))
    return envelope, db


def aligned(a, b):
    """Find one rigid lag, maximizing Pearson correlation of log-energy envelopes."""
    x, sx = a
    y, sy = b
    n = len(x)
    if n != len(y) or n < 10:
        raise ValueError("Expected same nontrivial duration")
    radius = min(25, n // 4)
    lag = np.arange(-radius, radius + 1)
    start = np.maximum(0, lag)
    other = np.maximum(0, -lag)
    size = n - np.abs(lag)

    def centered(z, offset):
        s = np.cumsum(np.r_[0, z])
        q = np.cumsum(np.r_[0, z * z])
        total = s[offset + size] - s[offset]
        power = q[offset + size] - q[offset] - total**2 / size
        return total, np.maximum(0, power)

    p, u = centered(x, start)
    q, v = centered(y, other)
    # np.correlate(x, y) at shift k compares x[i+k] with y[i].
    dots = np.correlate(np.pad(x, radius), y, "valid")
    denom = np.sqrt(u * v)
    corr = np.clip(
        np.divide(dots - p * q / size, denom, out=np.full_like(dots, -np.inf), where=denom > 1e-7), -1, 1
    )
    corr[denom <= 1e-7] = -np.inf
    if not np.isfinite(corr).any():
        raise ValueError("Empty energy variation")
    k = max(range(len(corr)), key=lambda i: (float(corr[i]), -abs(int(lag[i]))))
    j, h, r = start[k], other[k], size[k]
    delta = np.abs(sx[j : j + r] - sy[h : h + r]).mean()
    return [int(lag[k]), round(float(corr[k]), 7), round(float(delta), 7)]


@lru_cache(maxsize=1)
def directory():
    return arc.directory()


@lru_cache(maxsize=1)
def columns():
    return schema("speech")["columns"]


def extract(x):
    return vector(columns(), speech.features(x))


def measure(signals):
    if set(signals) != set(arc.SYSTEMS):
        raise ValueError("Missing voice")
    length = min(map(len, signals.values()))
    waves = {k: standardized(v, length) for k, v in signals.items()}
    reduced = {k: speech.narrow(v) for k, v in waves.items()}
    reference = spectrogram(waves["gt"])
    drift = {s: aligned(reference, spectrogram(waves[s])) for s in arc.MODELS}
    drift[CONTROL] = aligned(reference, spectrogram(reduced["gt"]))
    data = {}
    for view, source in zip(HISTORIES, (signals, waves, reduced), strict=True):
        data[view] = {s: extract(v) for s, v in source.items()}
    return dict(x=data, drift=drift)


def block_records(b):
    from scipy.signal import resample_poly

    entries = directory()
    with ExitStack() as stack:
        handles = {s: stack.enter_context(b.path(s).open("rb")) for s in arc.SYSTEMS}
        offsets = {s: arc.base_offset(entries, b, s) for s in arc.SYSTEMS}
        for i in range(b.start, b.end):
            slug = arc.key(entries["gt"][i])
            signals = {}
            raw = {}
            for s in arc.SYSTEMS:
                blob = arc.fetch(handles[s], offsets[s], entries[s][i])
                y, subtype = arc.native(blob)
                raw[s] = [len(y), subtype]
                signals[s] = resample_poly(y[: 24000 * 30], 2, 3)
            row = dict(case=arc.case(slug), group=arc.group(slug), raw=raw)
            try:
                row.update(measure(signals))
            except ValueError as e:
                if str(e) not in {
                    "Missing common time or energy",
                    "Empty energy variation",
                    "Too little non-silent audio",
                }:
                    raise
                row.update(error=str(e))
            yield row


def process(b):
    target = b.cached()
    meta = target.with_suffix(".json")
    spec = dict(version=VERSION, source=[sha256(b.path(s)) for s in arc.SYSTEMS], schema=columns())
    if not (target.exists() and meta.exists() and load_json(meta) == dict(**spec, sha256=sha256(target))):
        write(target, block_records(b))
        save_json(meta, dict(**spec, sha256=sha256(target)))
    return b.end - b.start


def prepare(workers):
    arc.WORK.mkdir(exist_ok=True, parents=True)
    blocks = arc.selected(directory())
    done = 0
    with mp.Pool(workers) as pool:
        for n in pool.imap_unordered(process, blocks):
            done += n
            print("voices", done, len(blocks), "blocks", flush=True)


def package():
    meta = load_json(arc.INFO)
    history = {r["case"]: r for r in read(arc.HISTORY)}
    blocks = arc.selected(directory())
    if len(blocks) != meta["blocks"] or len(history) != meta["aligned"]:
        raise ValueError("Stale archive selection")
    processing = Counter()
    codecs = {s: Counter() for s in arc.SYSTEMS}
    invalid = Counter()
    groups = set()
    overlength = Counter()

    def joined():
        for b in blocks:
            process(b)
            for r in read(b.cached()):
                info = history.pop(r["case"])
                if "error" in r:
                    invalid[r["error"]] += 1
                    continue
                if info["match"] not in ACCEPTED:
                    invalid[info["match"]] += 1
                    continue
                for s, (frames, codec) in r["raw"].items():
                    codecs[s][codec] += 1
                    overlength[s] += int(frames > 30 * 24000)
                groups.add(r["group"])
                processing[info["match"]] += 1
                yield dict(**r, source=info["match"], year=2019)

    path = DEST / "measurements.jsonl.gz"
    write(path, joined())
    if history or not processing:
        raise ValueError("Missing source evidence")
    counts = dict(
        **meta,
        revision=VERSION,
        sha256=sha256(path),
        accepted=processing,
        invalid=invalid,
        groups=len(groups),
        n=sum(processing.values()),
        columns=columns(),
        alignment=COLUMNS,
        views=HISTORIES,
        codecs=codecs,
        overlength=overlength,
    )
    save_json(INDEX, counts)
    print("matched", processing, "unavailable", invalid, "groups", len(groups), flush=True)


def rows():
    config = load_json(INDEX)
    path = DEST / "measurements.jsonl.gz"
    if sha256(path) != config["sha256"] or config["columns"] != columns() or config["revision"] != VERSION:
        raise ValueError("Stale voice records")
    seen = set()
    groups = set()
    for r in read(path):
        if (
            r["case"] in seen
            or r["source"] not in ACCEPTED
            or set(r["x"]) != set(HISTORIES)
            or r["year"] >= 2022
        ):
            raise ValueError("Invalid voice references")
        seen.add(r["case"])
        groups.add(r["group"])
        for x in r["x"].values():
            if set(x) != set(arc.SYSTEMS) or any(len(v) != len(columns()) for v in x.values()):
                raise ValueError("Incomplete paired voices")
        yield r
    if len(seen) != config["n"] or len(groups) != config["groups"]:
        raise ValueError("Changed vocal archive")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "package"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.workers)
    else:
        package()
