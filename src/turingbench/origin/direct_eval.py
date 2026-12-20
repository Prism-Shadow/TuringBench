"""Score raw held-out text. Publish grouped numerical predictions without text or lexical hashes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
from pathlib import Path

from . import segments, writing
from .catalog import RESULTS, load_json, matrix, schema, sha256
from .classify import observed_language
from .common import RAW, dump, read, uid, write
from .decoder import predict
from .direct import model_for

CACHE = RESULTS / "direct-cache"


def hanna():
    from .human_ratings import HOME, STORY

    grouped = {}
    with (RAW / "review/hanna_stories_annotations.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            grouped.setdefault(r["Prompt"], {})[r["Model"]] = r["Story"]
    selected = list(read(HOME / (STORY + ".jsonl.gz")))
    mapping = {r["case"]: r for r in selected}
    # Use source_row keys already verified in the archive, and realign by the original exports.
    from .human_ratings import match_human

    verified = match_human({q: items["Human"] for q, items in grouped.items()})
    if len(mapping) != len(verified):
        raise ValueError("Changed historical corpus")
    for prompt, (index, kind) in verified.items():
        key = uid("wp-test", index)
        r = mapping.pop(key)
        if r["verified"] != kind:
            raise ValueError("Mismatch at story")
        texts = grouped[prompt]
        yield dict(case=key, human=texts["Human"], variants={k: v for k, v in texts.items() if k != "Human"})
    if mapping:
        raise ValueError("Unmatched story inputs")


def evaluate(d, model, codec, device, batch):
    from .fragments import pairs
    from .human_ratings import STORY

    started = time.perf_counter()
    jobs = {}
    ready = []

    def item(text, explain=False):
        problem = segments.segment(text, codec.tok.backend_tokenizer)

        def register(t):
            key = segments.key(d, t)
            jobs[key] = t
            return key

        record = dict(
            query=register(problem),
            lang=observed_language(text),
            clipped=problem["clipped"],
            parts=len(problem["parts"]),
        )
        if explain:
            out = []
            if len(problem["parts"]) > 1:
                for j in range(len(problem["parts"])):
                    out.append(register(segments.drop(problem, j)))
            record["removed"] = out
        return record

    todo = {r["case"]: r for r in matrix(d, ["dev", "cal", "test", "external"])}
    for r in pairs(d):
        if r["split"] == "train":
            continue
        row = todo.pop(r["case"])
        if row["split"] != r["split"] or row["group"] != r["group"]:
            raise ValueError("Unexpected input split")
        check = r["split"] == "test"
        raw = [r["human"], r["ai"]]
        rec = dict(case=r["case"], x=[item(v, check) for v in raw])
        if row.get("other"):
            rec["other"] = {k: item(r["variants"][k]) for k in row["other"]}
        if row.get("stress"):
            rec["stress"] = {}
            for k in row["stress"]:
                if k == "stripped":
                    values = [writing.stripped(v) for v in raw]
                elif k == "equal":
                    n = min(48, *(len(writing.TOKEN.findall(v)) for v in raw))
                    values = [writing.prefix(v, n) for v in raw]
                else:
                    values = [r[k + "_" + v] for v in ("human", "ai")]
                rec["stress"][k] = [item(v) for v in values]
        ready.append(rec)
    if todo:
        raise ValueError(f"Incomplete holdout: {len(todo)}")
    if d == "fiction":
        for episode in hanna():
            ready.append(
                dict(
                    case=episode["case"],
                    study=STORY,
                    x=[item(episode["human"])],
                    other={m: item(v) for m, v in episode["variants"].items()},
                )
            )
    info = dict(
        version=segments.VERSION,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        features=schema(d)["sha256"],
    )
    inputs = sorted(jobs)
    # Fingerprint the entire request set, not short individual text fragments.
    info["request_set"] = hashlib.sha256(dump(ready).encode()).hexdigest()
    info["queries"] = len(inputs)
    root = Path("work") / "direct-eval" / d / uid(info)
    root.mkdir(exist_ok=True, parents=True)
    preds = {}
    for i in range(0, len(inputs), 2048):
        keys = inputs[i : i + 2048]
        path = root / f"{i}.jsonl.gz"
        if not path.exists():
            out = predict(model, codec, d, [jobs[k] for k in keys], device, batch)
            write(path, (dict(key=k, **v) for k, v in zip(keys, out, strict=True)))
        for k, row in zip(keys, read(path), strict=True):
            if row.pop("key") != k:
                raise ValueError("Wrong direct query")
            preds[k] = row
        print("direct", d, len(preds), len(inputs), round(time.perf_counter() - started, 1), flush=True)

    def convert(z):
        z.update(preds[z.pop("query")])
        if "removed" in z:
            z["removed"] = [preds[key]["margin"] for key in z["removed"]]

    for row in ready:
        for x in row["x"]:
            convert(x)
        for x in row.get("other", {}).values():
            convert(x)
        for anchors in row.get("stress", {}).values():
            for x in anchors:
                convert(x)
    path = CACHE / f"{d}.jsonl.gz"
    write(path, sorted(ready, key=lambda v: v["case"]))
    from .catalog import save_json

    save_json(CACHE / f"{d}.json", dict(info=info, sha256=sha256(path)))


def replay(d):
    path = CACHE / f"{d}.jsonl.gz"
    meta = load_json(CACHE / f"{d}.json")
    expected = {
        "version": segments.VERSION,
        "model": sha256(segments.ADAPTER / "adapter_model.safetensors"),
        "features": schema(d)["sha256"],
    }
    if not all(meta["info"].get(k) == v for k, v in expected.items()) or meta["sha256"] != sha256(path):
        raise ValueError("Stale direct outputs")
    return {r["case"]: r for r in read(path)}


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    opt = p.parse_args()
    torch.set_num_threads(4)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model, codec = model_for(opt.device, opt.base)
    for d in opt.domains or sorted(writing.TEXT_DOMAINS):
        if d not in writing.TEXT_DOMAINS:
            p.error("Unsupported domain")
        evaluate(d, model, codec, opt.device, opt.batch)
