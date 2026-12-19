"""Portable prompt/completion exports, strictly restricted to training examples."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from . import evidence, passages, segments
from .catalog import (
    ARTIFACTS,
    DATA,
    DOMAINS,
    load_json,
    matrix,
    save_json,
    schema,
    sha256,
)
from .common import RELEASE, read, uid, write
from .decoder import Codec
from .direct import PassageCodec
from .writing import TEXT_DOMAINS

OUT = RELEASE / "sft"
PROFILES = ("table", "readable", "passages")
SHARED = ("architecture", "fiction", "technical-blog")


def rights():
    return {k["book"]: k for k in read(RELEASE / "sources" / "book-rights.jsonl.gz")}


def credit(v, books):
    if "book" in v:
        number = v["book"]
        book = books[number]
        return dict(
            title=book["title"],
            credit=[r["name"] for r in book["contributors"]],
            license=book["rights"],
            url="https://www.gutenberg.org/ebooks/" + number,
            change="Excerpted and normalized. Generated continuation is separate.",
        )
    return {k: v[k] for k in ("title", "credit", "license", "url", "change")}


def config(profile):
    if profile not in PROFILES:
        raise ValueError("Unknown SFT profile")
    suffix = {"table": "", "readable": "-direct", "passages": "-passages"}[profile]
    return load_json(ARTIFACTS / f"training{suffix}.json")


def selected(d, profile):
    direct = profile == "readable"
    cfg = config(profile)
    if profile == "passages":
        path = DATA / "passages" / (d + ".jsonl.gz")
        manifest = cfg["data"][d]
        if sha256(path) != manifest["supervision_sha256"] or cfg["version"] != passages.VERSION:
            raise ValueError("Changed crop manifest")
        rows = [r for r in read(path) if r["split"] == "train"]
        if (
            len(rows) != manifest["train_windows"]
            or len({r["case"] for r in rows}) != manifest["train_pairs"]
            or manifest["train_pairs"] > cfg["settings"]["cap"]
        ):
            raise ValueError("Changed number of crops")
        return rows
    meta = cfg["data"][d]
    path = DATA / ("fragments" if direct else "supervision") / (d + ".jsonl.gz")
    if sha256(path) != meta["supervision_sha256"]:
        raise ValueError("Wrong SFT snapshot")
    if direct:
        tasks = [r for r in read(path) if r["split"] == "train"]
    else:
        tasks = sorted(read(path), key=lambda r: uid("subsample", r["case"]))
    selected = tasks[: cfg["settings"]["cap"] or None]
    if len(selected) != meta["train_pairs"]:
        raise ValueError("Changed training size")
    return selected


def crop_records(rows, examples, ids, d, books):
    """Rebuild only crops whose normalized source text can be distributed with attribution."""
    from .passage_train import crops

    seen = set()
    for task in rows:
        case = task["case"]
        key = (case, task["variant"])
        if (
            key in seen
            or task["targets"] != list(evidence.LABELS)
            or task["split"] != "train"
            or case not in ids
        ):
            raise ValueError("Invalid training crop")
        seen.add(key)
        if case not in examples:
            continue
        sample = examples[case]
        if sample["group"] != ids[case] or sample.get("domain", "fiction") != d or sample["split"] != "train":
            raise ValueError("Mismatched crop source")
        tokens = [passages.units(sample[name]) for name in ("human", "ai")]
        variants = list(crops(case, tokens, True))
        if not 0 <= task["variant"] < len(variants):
            raise ValueError("Unknown crop variant")
        selected = variants[task["variant"]]
        if task["width"] != selected["width"] or task["starts"] != selected["starts"]:
            raise ValueError("Changed crop boundaries")
        for i, label in enumerate(task["targets"]):
            yield dict(
                prompt=passages.PassageReader.text(d, selected["texts"][i]),
                completion=" " + label + "<|im_end|>",
                domain=d,
                case=case,
                group=ids[case],
                split="train",
                variant=task["variant"],
                width=task["width"],
                start=task["starts"][i],
                source=credit(sample, books),
                generator=sample["model"] if i else None,
            )


def records(profile="table", domains=None):
    direct = profile == "readable"
    public_text = profile in ("readable", "passages")
    valid = SHARED if public_text else DOMAINS
    subset = set(domains or valid)
    if not subset or not subset.issubset(valid):
        raise ValueError("Unavailable export domain")
    examples = {}
    if public_text:
        books = rights()
        for file in ("fiction", "technical"):
            for r in read(DATA / "readable" / (file + ".jsonl.gz")):
                if r["split"] == "train":
                    examples[r["case"]] = r
    for d in sorted(subset):
        s = schema(d)
        ids = {r["case"]: r["group"] for r in matrix(d, ["train"])}
        if profile == "passages":
            yield from crop_records(selected(d, profile), examples, ids, d, books)
            continue
        for task in selected(d, profile):
            case = task["case"]
            group = ids.pop(case)
            if int(uid("cross-fit", group)[:10], 16) % 5 != task["fold"]:
                raise ValueError("Wrong fold")
            if direct and case not in examples:
                continue
            for i, (name, label) in enumerate(zip(("human", "ai"), "RM", strict=True)):
                info = {}
                if direct:
                    sample = examples[case]
                    if sample.get("domain", "fiction") != d or group != sample["group"] or task["clipped"][i]:
                        raise ValueError("Unmatched direct example")
                    parts = segments.partition(segments.normalize(sample[name]))
                    if list(map(len, parts)) != task["lengths"][i]:
                        raise ValueError("Unexpected fragment boundaries")
                    prompt = segments.prompt(d, dict(parts=parts, clipped=False))
                    codes = segments.target(task["effects"][i])
                    info.update(source=credit(sample, books), generator=sample["model"] if i else None)
                else:
                    t = task["inputs"][i]
                    prompt = evidence.prompt(t, s["label"], s["columns"])
                    codes = evidence.target(t)
                answer = task["targets"][i]
                if answer != codes + label:
                    raise ValueError("Wrong supervision signal")
                completion = "".join(" " + c for c in answer) + "<|im_end|>"
                yield dict(
                    prompt=prompt,
                    completion=completion,
                    domain=d,
                    case=case,
                    group=group,
                    fold=task["fold"],
                    split="train",
                    **info,
                )


def package(folder=OUT, verify=False):
    index = {}
    for profile in PROFILES:
        file = folder / (profile + ".jsonl.gz")
        if not verify:
            write(file, records(profile))
        counts = Counter()
        for r, saved in zip_longest(records(profile), read(file)):
            if r != saved:
                raise ValueError("Changed prompt, label or attribution")
            counts[r["domain"]] += 1
        meta = config(profile)
        size = "train_windows" if profile == "passages" else "train_pairs"
        all_pairs = sum(r[size] for r in meta["data"].values())
        reader = {"passages": passages.PassageReader, "table": Codec, "readable": PassageCodec}[profile]
        if profile == "table" and sum(counts.values()) != all_pairs * 2:
            raise ValueError("Missing training input")
        index[profile] = dict(
            file=file.name,
            sha256=sha256(file),
            rows=sum(counts.values()),
            domains=dict(counts),
            base=meta["base"],
            revision=meta["revision"],
            trained_on=2 * all_pairs,
            response_weights=list(reader.weights),
        )
    path = folder / "index.json"
    if verify:
        if load_json(path) != index:
            raise ValueError("SFT index does not match")
    else:
        save_json(path, index)
    print("SFT prompts", {k: r["rows"] for k, r in index.items()}, flush=True)
    return index


def match_private():
    """Optional maintainer check on the original private inputs. Never export those inputs."""
    from .fragments import PRIVATE

    raw = {}
    for d in sorted(TEXT_DOMAINS):
        f = PRIVATE / (d + ".jsonl.gz")
        if sha256(f) != config("readable")["data"][d]["input_set_sha256"]:
            raise ValueError("Changed raw samples")
        if d in SHARED:
            raw.update({r["case"]: r for r in read(f) if r["split"] == "train"})
    for v in records("readable"):
        r = raw[v["case"]]
        i = int(v["generator"] is not None)
        if v["prompt"] != segments.prompt(v["domain"], r["inputs"][i]):
            raise ValueError("Different from original direct input")
    from .passage_train import PRIVATE as PRIVATE_CROPS

    crops = {}
    for d in sorted(TEXT_DOMAINS):
        f = PRIVATE_CROPS / (d + ".jsonl.gz")
        if sha256(f) != config("passages")["data"][d]["input_set_sha256"]:
            raise ValueError("Changed crop inputs")
        if d in SHARED:
            crops.update({(r["case"], r["variant"]): r for r in read(f) if r["split"] == "train"})
    for v in records("passages"):
        r = crops[v["case"], v["variant"]]
        i = int(v["generator"] is not None)
        if v["prompt"] != passages.PassageReader.text(v["domain"], r["texts"][i]):
            raise ValueError("Different from original passage input")
    print("Matched original inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "verify", "match-private"])
    p.add_argument("--folder", type=Path, default=OUT)
    a = p.parse_args()
    if a.action == "match-private":
        match_private()
    else:
        package(a.folder, a.action == "verify")
