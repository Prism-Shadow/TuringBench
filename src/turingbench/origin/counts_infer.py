"""Score independent items under a frozen adapter. Replay all feature and prompt construction offline."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from collections import Counter
from itertools import islice

from . import archive_inputs, archive_set, genres
from . import counts as c
from .catalog import DATA, load_json, save_json, sha256
from .common import dump, read, write
from .counts_tokens import Chinese, greedy, predictions

DIRECT = ("H", "M")
HOLDOUT = ("test", "external")
GREEDY_CAP = 12
GREEDY_LIMIT = 144
CHUNK = 640
FORMAT = 2


def dependency(d):
    h = load_json(c.TRAINING)
    info = load_json(c.INVENTORY)["datasets"][d]
    key = sha256(c.ADAPTER / "adapter_model.safetensors")
    if (
        h["inventory"] != sha256(c.INVENTORY)
        or h["adapter_sha256"] != key
        or h["config_sha256"] != sha256(c.ADAPTER / "adapter_config.json")
        or h["version"] != c.VERSION
        or not h["complete"]
        or sha256(c.path(d)) != info["reference"]
    ):
        raise ValueError("Inconsistent training or references")
    cross = None
    if d in genres.LABELS:
        cross = sha256(genres.index(d))
    elif d in archive_set.DOMAINS:
        cross = sha256(archive_set.path(DATA / "challenge", d))
    return dict(
        version=c.VERSION,
        domain=d,
        model=key,
        data=info["sample"],
        reference=info["reference"],
        cross=cross,
        format=FORMAT,
        greedy_cap=GREEDY_CAP,
        limit=GREEDY_LIMIT,
    )


def cases(d):
    """Direct pairs are scored just once, even for the selected genre setting."""
    rows = list(c.matrix(d))
    if c.fingerprint(d, rows) != load_json(c.INVENTORY)["datasets"][d]["sample"]:
        raise ValueError("Inconsistent measurement archive")
    free = {r["case"] for r in c.draw(rows, "test", GREEDY_CAP)}
    items = {r["case"]: r for r in rows if r["split"] != "train"}
    for key, r in items.items():
        for tag, x in zip(DIRECT, r["x"], strict=True):
            yield r, tag, x, key in free
    if d in genres.LABELS:
        for sample in genres.checked(d):
            if sample["split"] != "test" or sample["primary"] is None:
                continue
            r = items[sample["case"]]
            if sample["human"] != r["x"][0] or sample["ai"][sample["primary"]] != r["x"][1]:
                raise ValueError("Genre sample does not match pair")
            for j, x in enumerate(sample["ai"]):
                if x and j != sample["primary"]:
                    yield r, f"v{j:02d}", x, False
    elif d in archive_set.DOMAINS:
        extra = archive_inputs.additional(d)
        for key, r in items.items():
            if r["split"] not in HOLDOUT:
                continue
            q = extra[key]
            if any(q[k] != r[k] for k in ("group", "split", "lang")) or set(q["x"]) - set(
                archive_inputs.ALTERNATES
            ):
                raise ValueError("Alternative generator split differs")
            for tag, x in sorted(q["x"].items()):
                yield r, tag, x, False


def examples(d):
    ref = c.reference(d)
    for r, tag, x, free in cases(d):
        cells = c.clues(ref, x)
        messages = {k: c.generate(d, v) for k, v in c.variants(cells) if k == "full" or r["split"] in HOLDOUT}
        digest = hashlib.sha256(dump(messages).encode()).hexdigest()[:32]
        key = dict(case=r["case"], tag=tag, split=r["split"], input=digest)
        yield key, messages, free, cells, r["group"], r["lang"]


def inspect(d):
    count = Counter()
    total = 0
    for key, messages, free, *_ in examples(d):
        count[key["split"]] += 1
        count["extra"] += int(key["tag"] not in DIRECT)
        count["free"] += int(free)
        total += len(messages)
    print(d, total, dict(count), flush=True)
    return total


def batch_scores(model, codec, dataset, device, batch, free_batch):
    size = len(dataset)
    if size == 0 or batch <= 0 or free_batch <= 0:
        raise ValueError("Expected nonempty input")
    locations = []
    inputs = []
    results = [{} for _ in range(size)]
    trace = [None] * size
    for j, (key, messages, *_) in enumerate(dataset):
        for slot, pair in messages.items():
            locations.append((j, slot))
            inputs.append(pair)
    encoded = codec.encode(inputs)
    ordering = sorted(
        range(len(inputs)), key=lambda i: (locations[i][1] != "full", sum(map(len, encoded[i])))
    )
    for start in range(0, len(ordering), batch):
        part = ordering[start : start + batch]
        audit = [locations[i][1] == "full" for i in part]
        scores = predictions(model, codec, [encoded[i] for i in part], device, audit=audit)
        for i, pred in zip(part, scores, strict=True):
            j, slot = locations[i]
            results[j][slot] = pred if slot == "full" else pred["margin"]
    free = [i for i, (j, slot) in enumerate(locations) if slot == "full" and dataset[j][2]]
    for start in range(0, len(free), free_batch):
        part = free[start : start + free_batch]
        res = greedy(
            model,
            codec,
            [encoded[i] for i in part],
            device,
            limit=GREEDY_LIMIT,
            prompts=[inputs[i][0] for i in part],
        )
        for i, out in zip(part, res, strict=True):
            trace[locations[i][0]] = out
    for j, record in enumerate(results):
        yield dict(**dataset[j][0], output=record, free=trace[j])


def validate(pred, key, messages, free):
    scores = pred["output"]
    if (
        set(pred) != set(key) | {"output", "free"}
        or any(pred[k] != v for k, v in key.items())
        or set(scores) != set(messages)
        or free != (pred["free"] is not None)
    ):
        raise ValueError("Wrong prompt or omitted variant")
    raw = scores["full"]
    if (
        set(raw) != {"margin", "tokens", "choice", "corrections"}
        or raw["choice"] not in (None, 0, 1)
        or not (0 <= raw["corrections"] <= raw["tokens"] <= GREEDY_LIMIT - 2 and raw["tokens"] > 0)
        or not math.isfinite(raw["margin"])
        or not all(math.isfinite(v) for name, v in scores.items() if name != "full")
    ):
        raise ValueError("Invalid teacher audit")
    if free:
        from . import counts_errors

        z = pred["free"]
        if not counts_errors.valid(z.get("lines")):
            raise ValueError("Missing free line check")
        if (
            not 0 <= z["length"] <= GREEDY_LIMIT
            or z["choice"] not in (None, 0, 1)
            or z["strict"]
            != (
                z["choice"] is not None
                and z["exact"]
                and z["text_exact"]
                and z["stopped"]
                and z["length"] == raw["tokens"] + 1
            )
        ):
            raise ValueError("Invalid autoregressive audit")


def checked(d):
    meta = load_json(c.path(d, "manifest"))
    raw = c.path(d, "raw")
    if meta["dependencies"] != dependency(d) or sha256(raw) != meta["sha256"]:
        raise ValueError("Scores from a different adapter or archive")
    counts = Counter()
    for pred, (key, messages, free, cells, group, lang) in zip(read(raw), examples(d), strict=True):
        validate(pred, key, messages, free)
        counts[key["split"]] += 1
        yield pred, cells, group, lang
    if counts != meta["counts"]:
        raise ValueError("Wrong origin coverage")


def score(d, model, codec, device, batch, free_batch):
    stamp = dependency(d)
    raw = c.path(d, "raw")
    manifest = c.path(d, "manifest")
    t = time.monotonic()
    if raw.exists() and manifest.exists():
        old = load_json(manifest)
        if old["dependencies"] == stamp and old["sha256"] == sha256(raw):
            print(d, "current", flush=True)
            return
    counts = Counter()
    totals = Counter()
    seen = iter(examples(d))

    def output():
        while rows := list(islice(seen, CHUNK)):
            for pred, (key, messages, free, *_) in zip(
                batch_scores(model, codec, rows, device, batch, free_batch), rows, strict=True
            ):
                validate(pred, key, messages, free)
                counts[key["split"]] += 1
                totals.update(
                    prompts=len(messages), items=1, free=int(free), tokens=pred["output"]["full"]["tokens"]
                )
                yield pred
            print(d, totals["items"], totals["prompts"], round(time.monotonic() - t, 1), flush=True)

    write(raw, output())
    save_json(
        manifest,
        dict(
            dependencies=stamp,
            counts=counts,
            totals=totals,
            sha256=sha256(raw),
            device=device,
            batch=batch,
            free_batch=free_batch,
            chunk=CHUNK,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", default=24, type=int)
    p.add_argument("--free-batch", default=12, type=int)
    p.add_argument("--threads", default=4, type=int)
    args = p.parse_args()
    domains = args.domains or c.NAMES
    if set(domains) - set(c.NAMES):
        p.error("Unrecognized experimental domain")
    if args.inspect:
        print("total", sum(inspect(d) for d in domains))
    else:
        import torch

        from .decoder import load_adapter

        torch.set_num_threads(args.threads)
        for d in domains:
            dependency(d)
        model, tok = load_adapter(device=args.device, adapter=c.ADAPTER)
        codec = Chinese(tok)
        for d in domains:
            score(d, model, codec, args.device, args.batch, args.free_batch)
