"""Audit all historical supervision and export only the distributable subset with attribution."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest

from . import archive_set as arc
from . import export_sft, segments
from .catalog import DATA, load_json, save_json, sha256
from .common import read, uid, write
from .direct import PassageCodec
from .evidence import BASE, BASE_REVISION

PUBLIC = arc.OUTPUT / "readable.jsonl.gz"
INDEX = arc.OUTPUT / "index.json"


def check(task, entry):
    if (
        entry["case"] != task["case"]
        or task["split"] != entry["split"]
        or task["split"] not in ("train", "dev")
    ):
        raise ValueError("Non-training text in historical supervision")
    expected = int(uid("cross-fit", entry["group"])[:10], 16) % 5 if task["split"] == "train" else None
    if expected != task["fold"]:
        raise ValueError("Unexpected historical supervision fold")
    if set(task) != {"case", "fold", "split", "targets", "clipped", "effects", "lengths"}:
        raise ValueError("Unexpected supervision fields")
    for letter, effects, lengths, cropped, target in zip(
        "RM", task["effects"], task["lengths"], task["clipped"], task["targets"], strict=True
    ):
        if (
            not 1 <= len(lengths) <= segments.MAX_PARTS
            or min(lengths) < 1
            or type(cropped) is not bool
            or len(effects) != (len(lengths) if len(lengths) > 1 else 0)
            or target != segments.target(effects) + letter
        ):
            raise ValueError("Changed fragment target")


def material(books, examples, task, group, d):
    if task["case"] not in examples or task["split"] != "train":
        return
    item = examples.pop(task["case"])
    if (
        d not in export_sft.SHARED
        or item.get("domain", "fiction") != d
        or group != item["group"]
        or item["split"] != "train"
        or any(task["clipped"])
    ):
        raise ValueError("Mismatched public text")
    for i, side in enumerate(("human", "ai")):
        parts = segments.partition(segments.normalize(item[side]))
        if list(map(len, parts)) != task["lengths"][i]:
            raise ValueError("Changed public fragment boundaries")
        yield dict(
            prompt=segments.prompt(d, dict(parts=parts, clipped=False)),
            completion="".join(" " + c for c in task["targets"][i]) + "<|im_end|>",
            case=task["case"],
            domain=d,
            group=group,
            fold=task["fold"],
            split="train",
            source=export_sft.credit(item, books),
            generator=item["model"] if i else None,
        )


def records(stats):
    examples = {}
    books = export_sft.rights()
    for name in ("fiction", "technical"):
        for r in read(DATA / "readable" / (name + ".jsonl.gz")):
            if r["split"] == "train":
                if r["case"] in examples:
                    raise ValueError("Duplicate public case")
                examples[r["case"]] = r
    for d in arc.DOMAINS:
        sources = {r["case"]: r for r in arc.selected(d)}
        tasks = arc.path(arc.OUTPUT / "fragments", d)
        counts = Counter()
        public = 0
        for task in read(tasks):
            r = sources.pop(task["case"])
            check(task, r)
            counts[task["split"]] += 1
            for item in material(books, examples, task, r["group"], d):
                public += 1
                yield item
        if not 0 < counts["train"] <= 2000 or not 0 < counts["dev"] <= 96:
            raise ValueError("Invalid historical training or development size")
        stats[d] = dict(
            train_pairs=counts["train"],
            dev_pairs=counts["dev"],
            shared=public,
            supervision_sha256=sha256(tasks),
        )


def changes(before, after):
    if before[4] != after[4]:
        raise ValueError("Source changed")
    a, b = (segments.signed(x[:4]) for x in (before, after))
    if before == after:
        return "same"
    if a == b:
        return "order"
    if any((c, -v) in b for c, v in a):
        return "opposite"
    if not a and b:
        return "new"
    if a and not b:
        return "none"
    return "other"


def comparison(d):
    def get(folder):
        return {r["case"]: r for r in read(arc.path(folder / "fragments", d)) if r["split"] == "train"}

    old, new = get(DATA), get(arc.OUTPUT)
    common = old.keys() & new.keys()
    stats = {}
    for i, name in enumerate(("human", "ai")):
        by_type = Counter()
        for case in sorted(common):
            a, b = old[case], new[case]
            if a["fold"] != b["fold"]:
                raise ValueError("Changed training fold")
            if (d, i) != ("copywriting", 0) and any(a[k][i] != b[k][i] for k in ("lengths", "clipped")):
                raise ValueError("Different fragment boundaries on a retained text")
            by_type[changes(a["targets"][i], b["targets"][i])] += 1
        stats[name] = dict(by_type)
    return dict(original=len(old), current=len(new), common=len(common), labels=stats)


def match_private(trained=False):
    """Check each public prompt and token boundary against the isolated training files."""
    import os
    from pathlib import Path

    from tokenizers import Tokenizer

    root = Path(os.getenv("TB_STUDENT") or Path(os.getenv("TB_MODELS", "models")) / BASE.split("/")[-1])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    end = tok.token_to_id("<|im_end|>")
    if end is None:
        raise ValueError("Expected Qwen3 tokenizer")

    def encode(value):
        return tok.encode(value, add_special_tokens=False).ids

    trained_data = load_json(arc.MODEL / "training.json")["data"] if trained else None
    public = {(r["case"], int(r["generator"] is not None)): r for r in read(PUBLIC)}
    count = len(public)
    if count != load_json(INDEX)["rows"]:
        raise ValueError("Duplicated historical public prompt")
    checked = 0
    for d in arc.DOMAINS:
        path = arc.path(arc.SCRATCH / "work/fragments", d)
        if trained_data and sha256(path) != trained_data[d]["input_set_sha256"]:
            raise ValueError("Different private inputs at training time")
        tasks = read(arc.path(arc.OUTPUT / "fragments", d))
        for task, raw in zip(tasks, read(path), strict=True):
            for k in ("case", "split", "fold", "targets"):
                if task[k] != raw[k]:
                    raise ValueError("Different historical private target")
            for i, problem in enumerate(raw["inputs"]):
                if (
                    list(map(len, problem["parts"])) != task["lengths"][i]
                    or problem["clipped"] != task["clipped"][i]
                ):
                    raise ValueError("Mismatched private boundaries")
                checked += 1
                item = public.pop((task["case"], i), None)
                if item is None:
                    continue
                prompt = segments.prompt(d, problem)
                answer = [encode(" " + c) for c in task["targets"][i]]
                if any(len(code) != 1 for code in answer):
                    raise ValueError("Unexpected historical output alphabet")
                tokens = encode(prompt) + [code[0] for code in answer] + [end]
                if prompt != item["prompt"] or tokens != encode(item["prompt"] + item["completion"]):
                    raise ValueError("Different public prompt or token boundary")
    if public:
        raise ValueError("Historical input missing in private files")
    print("matched private records", checked, "public sequences", count)


def package(verify=False, trained=False):
    stats = {}
    if not verify:
        write(PUBLIC, records({}))
    n = 0
    for a, b in zip_longest(records(stats), read(PUBLIC)):
        if a != b:
            raise ValueError("Changed archived training input")
        n += 1
    index = dict(
        file=PUBLIC.name,
        sha256=sha256(PUBLIC),
        rows=n,
        base=BASE,
        revision=BASE_REVISION,
        reader=segments.VERSION,
        response_weights=list(PassageCodec.weights),
        domains=stats,
        comparison={d: comparison(d) for d in arc.DOMAINS},
        training_rows=sum(x["train_pairs"] for x in stats.values()) * 2,
        selection=sha256(arc.SELECTION),
    )
    if verify:
        if load_json(INDEX) != index:
            raise ValueError("Different archived supervision inventory")
    else:
        save_json(INDEX, index)
    if trained:
        h = load_json(arc.MODEL / "training.json")
        trained_fields = ("train_pairs", "dev_pairs", "supervision_sha256")
        if (
            h["selection"] != index["selection"]
            or set(h["data"]) != set(stats)
            or any(h["data"][d][k] != v[k] for d, v in stats.items() for k in trained_fields)
        ):
            raise ValueError("Different inventory at training time")
    print("training rows", index["training_rows"], "public training rows", n)
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--trained", action="store_true")
    p.add_argument("--match-private", action="store_true", help="Also read the original training files")
    a = p.parse_args()
    package(a.verify or a.match_private, a.trained)
    if a.match_private:
        match_private(a.trained)
