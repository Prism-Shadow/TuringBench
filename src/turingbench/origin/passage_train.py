"""Generate equal-length, private crop pairs and validate case-wise provenance before LoRA training."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from . import passages as p
from .catalog import ARTIFACTS, DATA, matrix, schema, sha256
from .common import read, uid, write
from .evidence import LABELS
from .writing import TEXT_DOMAINS

PRIVATE = Path("work/passages")
PUBLIC = DATA / "passages"
HISTORY = ARTIFACTS / "training-passages.json"
CAP = 3000
DEV = 128


def originals(d, splits):
    from . import fragments, zh_history

    selected = set(splits)
    ads = {}
    if d == "copywriting":
        ads = {r["case"]: r for r in read(zh_history.TEXTS) if r["split"] in selected}
    control = {r["case"]: r for r in matrix(d, list(selected))}
    for r in fragments.pairs(d):
        if r["split"] not in selected:
            continue
        row = control.pop(r["case"])
        if r["group"] != row["group"] or r["split"] != row["split"]:
            raise ValueError("Mismatched passage data")
        if d == "copywriting":
            ad = ads.pop(r["case"])
            if ad["group"] != r["group"] or ad["study"] != r["human"]:
                raise ValueError("Unverified original copy")
            r = dict(r, human=ad["original"], masked=r["human"])
        yield r
    if control or ads:
        raise ValueError("Missing sources")


def crops(key, pair, train):
    if len(pair) != 2:
        raise ValueError("Need two texts")
    n = min(len(pair[0]), len(pair[1]), p.WIDTH)
    if n < p.MIN_TRAIN:
        return
    lengths = [n]
    shorter = (12, 24)[int(uid("secondary", key), 16) % 2]
    if train and n > shorter:
        lengths.append(shorter)
    for j, width in enumerate(lengths):
        position = int(uid("passage-position", key, j), 16)
        starts = [position * (len(u) - width + 1) // (1 << 96) for u in pair]
        values = [p.normalized(u[a : a + width]) for u, a in zip(pair, starts, strict=True)]
        yield dict(width=width, starts=starts, texts=values)


def metadata(r):
    return {key: value for key, value in r.items() if key != "texts"}


def build(d):
    from .fragments import local_check

    totals = Counter()
    raw = []
    for r in originals(d, ("train", "dev")):
        train = r["split"] == "train"
        values = [r["human"], r["ai"]]
        if train and not all(local_check(t) for t in values):
            totals["filtered"] += 1
            continue
        pieces = list(crops(r["case"], [p.units(t) for t in values], train))
        if not pieces:
            totals[r["split"] + "_brief"] += 1
            continue
        raw.append((r, pieces))
    result = []
    for split, limit in (("train", CAP), ("dev", DEV)):
        ordered = sorted(
            (v for v in raw if v[0]["split"] == split), key=lambda v: uid("crop-subsample", v[0]["case"])
        )
        totals[split + "_pairs"] = min(len(ordered), limit)
        for item, pieces in ordered[:limit]:
            for i, piece in enumerate(pieces):
                totals[split + "_windows"] += 1
                result.append(dict(case=item["case"], split=split, variant=i, targets=list(LABELS), **piece))
    if not totals["dev_pairs"] or not totals["train_pairs"]:
        raise ValueError("No eligible crops in a partition")
    write(PRIVATE / f"{d}.jsonl.gz", result)
    write(PUBLIC / f"{d}.jsonl.gz", map(metadata, result))
    print(d, dict(totals), flush=True)
    return dict(domain=d, **totals)


def prepare(codec, domains, cap, dev_cap):
    samples, dev, stats = [], {}, {}
    for d in domains:
        if d not in TEXT_DOMAINS:
            raise ValueError("Only text supported")
        file = PUBLIC / f"{d}.jsonl.gz"
        local = PRIVATE / f"{d}.jsonl.gz"
        rows = {"train": [], "dev": []}
        pool = {r["case"]: r["split"] for r in matrix(d, ["train", "dev"])}
        seen = set()
        for a, b in zip(read(file), read(local), strict=True):
            key = a["case"]
            if (
                metadata(b) != a
                or pool.get(key) != a["split"]
                or a["targets"] != list(LABELS)
                or not p.MIN_TRAIN <= a["width"] <= p.WIDTH
                or (key, a["variant"]) in seen
                or len(b["texts"]) != 2
            ):
                raise ValueError("Invalid crop supervision")
            rows[a["split"]].append(b)
            seen.add((key, a["variant"]))
        table = {}
        for k, limit in (("train", cap), ("dev", dev_cap)):
            chosen = set(list(dict.fromkeys(r["case"] for r in rows[k]))[:limit])
            source = [r for r in rows[k] if r["case"] in chosen]
            prompts = [v for r in source for v in r["texts"]]
            codes = codec.encode(d, prompts)
            if not codes:
                raise ValueError("Missing labels")
            if k == "train":
                samples.extend((seq, codec.answer(LABELS[i % 2])) for i, seq in enumerate(codes))
            else:
                dev[d] = [(seq, i % 2) for i, seq in enumerate(codes)]
            table[k + "_pairs"] = len(chosen)
            table[k + "_windows"] = len(source)
        stats[d] = dict(
            **table,
            data_sha256=schema(d)["sha256"],
            supervision_sha256=sha256(file),
            input_set_sha256=sha256(local),
        )
    return samples, dev, stats


def quality(model, codec, development, device, batch_size):
    import numpy as np

    from .metrics import roc

    model.eval()
    all_cases = [(d, *item) for d, rows in development.items() for item in rows]
    all_cases.sort(key=lambda row: len(row[1]))
    by_domain = {d: [] for d in development}
    for start in range(0, len(all_cases), batch_size):
        batch = all_cases[start : start + batch_size]
        raw = p.margin(model, codec, [v[1] for v in batch], device)
        for (d, _, y), z in zip(batch, raw, strict=True):
            by_domain[d].append((y, z))
    table = {}
    for d, rows in by_domain.items():
        y, z = np.asarray(rows).T
        table[d] = dict(n=len(y), auc=roc(y, z), log_loss=float(np.logaddexp(0, z * (1 - 2 * y)).mean()))
    macro = {k: mean(r[k] for r in table.values()) for k in ("auc", "log_loss")}
    return dict(utility=macro["auc"], macro=macro, domains=table)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("domains", nargs="*")
    args = a.parse_args()
    if set(args.domains) - set(TEXT_DOMAINS):
        a.error("Unsupported domain")
    stats = [build(d) for d in args.domains or sorted(TEXT_DOMAINS)]
    if not args.domains:
        from .catalog import save_json

        save_json(p.OUTPUT / "selection.json", stats)
