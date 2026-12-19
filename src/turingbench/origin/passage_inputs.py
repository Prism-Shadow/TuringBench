"""Index bounded, normalized text windows in the private directory. Export numerical scores only."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from . import passage_train, writing
from . import passages as p
from .catalog import load_json, matrix, save_json, schema, sha256
from .classify import observed_language
from .common import read, write
from .text_transfer import ARCHIVES

TEST = ("test", "external")
WORK = Path("work/passage-inputs")
CACHE = p.OUTPUT / "scores"
BATCH = 48


class Index:
    """Deduplication here only saves identical forward calls. It does not remove evaluation items."""

    def __init__(self):
        self.keys = {}
        self.crops = {}

    def note_training(self, d):
        self.crops[d] = {
            text
            for r in read(passage_train.PRIVATE / f"{d}.jsonl.gz")
            if r["split"] == "train"
            for text in r["texts"]
        }

    def record(self, d, value, tokens=None):
        tokens = p.units(value) if tokens is None else tokens
        windows = p.windows(tokens)
        queries = [self.keys.setdefault((d, item["text"]), len(self.keys)) for item in windows]
        widths = [v["units"] for v in windows]
        record = dict(
            domain=d, script=observed_language(value), units=len(tokens), queries=queries, widths=widths
        )
        if d in self.crops:
            record["seen"] = sum(v["text"] in self.crops[d] for v in windows)
        return record

    def save(self, tag, examples, provenance):
        queries = WORK / f"{tag}-queries.jsonl.gz"
        details = WORK / f"{tag}-index.jsonl.gz"
        write(queries, (dict(d=d, text=text) for d, text in self.keys))
        write(details, examples)
        save_json(
            WORK / f"{tag}.json",
            dict(
                version=p.VERSION,
                requests=len(self.keys),
                inputs=len(examples),
                queries=sha256(queries),
                details=sha256(details),
                **provenance,
            ),
        )
        print(tag, len(examples), len(self.keys), flush=True)


def regular(d, *, extra=True):
    idx = Index()
    idx.note_training(d)
    experiments = ("cal", *TEST)
    info = dict(data=schema(d)["sha256"], training=sha256(passage_train.PUBLIC / f"{d}.jsonl.gz"))
    additions = {}
    if extra:
        from .challenge_pack import PRIVATE

        info["challenge"] = sha256(PRIVATE)
        additions = {r["case"]: r for r in read(PRIVATE) if r["domain"] == d}
    expected = {r["case"]: r for r in matrix(d, list(experiments))}
    records = []
    for r in passage_train.originals(d, experiments):
        case = r["case"]
        reference = expected.pop(case)
        original = [r["human"], r["ai"]]
        native = {k: idx.record(d, t) for k, t in zip(("human", "ai"), original, strict=True)}
        views = dict(native=native)
        if r["split"] in TEST:
            for key in reference.get("other", {}):
                if key in native:
                    raise ValueError("Unexpected extra generator name")
                native[key] = idx.record(d, r["variants"][key])
            if extra:
                from .challenge_files import MODELS

                addon = additions.pop(case)
                if (
                    addon["human"] != r.get("masked", r["human"])
                    or addon["group"] != r["group"]
                    or addon["split"] != r["split"]
                    or set(addon["variants"]) - set(MODELS)
                ):
                    raise ValueError("Mismatched held-out task")
                for key, text in addon["variants"].items():
                    if key in native:
                        raise ValueError("Held-out generator already in primary")
                    native[key] = idx.record(d, text)
            if d == "copywriting":
                views["masked"] = dict(human=idx.record(d, r["masked"]), ai=native["ai"])
            pair = list(map(p.units, original))
            cap = min(map(len, pair))
            for name, width in (("equal", p.WIDTH), ("mixed", 6 * p.WIDTH)):
                if name == "mixed" and cap <= p.WIDTH:
                    continue
                width = min(width, cap)
                v = {}
                for k, t, tokens in zip(("human", "ai"), original, pair, strict=True):
                    text = t[: tokens[width - 1][1]] if width else ""
                    v[k] = idx.record(d, text, tokens[:width])
                views[name] = v
            views["stripped"] = {
                k: idx.record(d, writing.stripped(t)) for k, t in zip(("human", "ai"), original, strict=True)
            }
        records.append(dict(case=case, group=r["group"], split=r["split"], views=views))
    if additions or expected:
        raise ValueError("Missing passage inputs")
    idx.save(d if extra else "pilot-" + d, records, info)


def source_edit_flags(source):
    """Join the original editing intervals to the exact character offsets of the clean text."""
    from .public_text import trajectories

    titles, versions = trajectories()
    lookup = {(titles[k], model): seq for (k, model), seq in versions.items()}
    out = {}
    for item in source:
        seq = lookup[item["document"], item["model"]]
        for k, r in seq.items():
            text = item["texts"][f"v{k}"]
            out[item["case"], f"v{k}"] = marked(text, r)
    return out


def marked(text, r):
    from .public_text import alnum, edit_flags

    if alnum(text) != alnum(r["text"]):
        return None
    mask = iter(edit_flags(r))
    flags = [next(mask) if c.isalnum() else None for c in text]
    out = []
    tokens = p.units(text)
    for win in p.windows(tokens):
        # Only alphanumerics in units we actually kept. A normalized number represents the source number.
        visible = []
        for start, end, term in tokens[win["first"] : win["stop"]]:
            values = [x for x in flags[start:end] if x is not None]
            visible.extend(values if term == "0" else values[:24])
        if not visible:
            raise ValueError("Empty labels")
        out.append([len(visible), sum(visible)])
    return out


def public(tag):
    from . import public_text as source
    from .routes import text_route

    idx = Index()
    records = []
    material = source.records(tag, True)
    flags = source_edit_flags(material) if tag == "edits" else {}
    for r in material:
        views = {"native": {}}
        for key, text in r["texts"].items():
            if tag == "edits":
                item = idx.record("abstract", text)
                item["positions"] = flags[r["case"], key]
                if item["positions"] is not None and len(item["positions"]) != len(item["queries"]):
                    raise ValueError("Unequal position count")
            else:
                proposal = text_route(text)[0]
                item = idx.record(proposal["domain"], text)
                item["route"] = proposal["probability"]
            views["native"][key] = item
        records.append(dict(case=r["case"], group=r["group"], views=views))
    idx.save(tag, records, dict(source=sha256(source.HOME / (tag + ".json"))))


def archive(tag):
    from . import transfer_cases as cases
    from .catalog import vector

    d = ARCHIVES[tag]
    cols = schema(d)["columns"]
    idx = Index()
    idx.note_training(d)
    raw = cases.raw(tag)
    records = []
    for r in cases.observations(tag):
        texts = raw.pop(r["case"])
        views = {}
        if set(texts) != set(r["views"]):
            raise ValueError("Different external versions")
        for name, answers in r["views"].items():
            if set(answers) != set(texts[name]):
                raise ValueError("External sources changed")
            views[name] = {}
            for side, expected in answers.items():
                value = texts[name][side]
                if vector(cols, writing.features(value)) != expected:
                    raise ValueError("Changed archival measurements")
                views[name][side] = idx.record(d, value)
        records.append(dict(case=r["case"], group=r["group"], views=views))
    if raw:
        raise ValueError("Unmatched external content")
    idx.save(
        tag,
        records,
        dict(
            source=load_json(cases.HOME / "index.json")["archives"][tag],
            training=sha256(passage_train.PUBLIC / (d + ".jsonl.gz")),
        ),
    )


def signature(tag):
    meta = load_json(WORK / f"{tag}.json")
    if meta["version"] != p.VERSION:
        raise ValueError("Stale passage inputs")
    return dict(meta, weights=sha256(p.MODEL / "adapter_model.safetensors"))


def gather(entries, scores):
    for r in entries:
        for view in r["views"].values():
            for v in view.values():
                v["parts"] = [[n, scores[i]] for n, i in zip(v.pop("widths"), v.pop("queries"), strict=True)]
                if sum(n for n, _ in v["parts"]) > v["units"]:
                    raise ValueError("Repeated window")
        yield r


def infer(tags, device="cuda", batch=BATCH, base=None):
    import torch

    from .decoder import load_adapter

    torch.set_num_threads(4)
    model, tok = load_adapter(base, device, p.MODEL)
    codec = p.PassageReader(tok)
    for tag in tags:
        started = time.perf_counter()
        meta = signature(tag)
        queries = WORK / f"{tag}-queries.jsonl.gz"
        details = WORK / f"{tag}-index.jsonl.gz"
        target = CACHE / f"{tag}.jsonl.gz"
        config = CACHE / f"{tag}.json"
        if (sha256(queries), sha256(details)) != (meta["queries"], meta["details"]):
            raise ValueError("Changed passage materials")
        if target.exists() and config.exists() and load_json(config) == dict(meta, sha256=sha256(target)):
            print(tag, "available", flush=True)
            continue
        grouped = defaultdict(list)
        for i, r in enumerate(read(queries)):
            grouped[r["d"]].append((i, r["text"]))
        scores = [None] * meta["requests"]
        done = 0
        for d, requests in sorted(grouped.items()):
            for i in range(0, len(requests), 8192):
                chunk = requests[i : i + 8192]
                values = p.score_texts(model, codec, d, [x[1] for x in chunk], device, batch)
                for (j, _), z in zip(chunk, values, strict=True):
                    scores[j] = z
                done += len(chunk)
                print(tag, d, done, len(scores), round(time.perf_counter() - started, 1), flush=True)
        if any(s is None for s in scores):
            raise ValueError("Missing forward scores")
        write(target, gather(read(details), scores))
        save_json(config, dict(meta, sha256=sha256(target)))


def recorded(tag):
    meta = load_json(CACHE / f"{tag}.json")
    path = CACHE / f"{tag}.jsonl.gz"
    if (
        meta["version"] != p.VERSION
        or meta["weights"] != sha256(p.MODEL / "adapter_model.safetensors")
        or meta["sha256"] != sha256(path)
    ):
        raise ValueError("Bad passage score cache")
    if tag in writing.TEXT_DOMAINS:
        if meta["data"] != schema(tag)["sha256"] or meta["training"] != sha256(
            passage_train.PUBLIC / f"{tag}.jsonl.gz"
        ):
            raise ValueError("Changed primary material")
        if meta["challenge"] != load_json(p.OUTPUT.parent / "challenge-inputs.json")["digest"]:
            raise ValueError("Stale generator cache")
    elif tag in ARCHIVES:
        from . import transfer_cases as cases

        d = ARCHIVES[tag]
        if meta["source"] != load_json(cases.HOME / "index.json")["archives"][tag] or meta[
            "training"
        ] != sha256(passage_train.PUBLIC / (d + ".jsonl.gz")):
            raise ValueError("Changed archive or training membership")
    elif tag == "boundary-stories":
        from .boundary import INDEX

        if meta["source"] != sha256(INDEX) or meta["training"] != sha256(
            passage_train.PUBLIC / "fiction.jsonl.gz"
        ):
            raise ValueError("Changed story sample or training provenance")
    else:
        from .public_text import HOME

        if meta["source"] != sha256(HOME / (tag + ".json")):
            raise ValueError("Changed external material")
    source = list(read(path))
    if not len(source) == len({r["case"] for r in source}) == meta["inputs"]:
        raise ValueError("Missing tasks")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "pilot", "infer"))
    parser.add_argument("domains", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--base")
    a = parser.parse_args()
    tags = sorted(writing.TEXT_DOMAINS) + ([] if a.step == "pilot" else [*sorted(ARCHIVES), "edits", "news"])
    if set(a.domains) - set(tags):
        parser.error("Unknown collection")
    tags = a.domains or tags
    if a.step == "infer":
        infer(tags, a.device, a.batch, a.base)
    else:
        for name in tags:
            if name in writing.TEXT_DOMAINS:
                regular(name, extra=a.step != "pilot")
            elif name in ARCHIVES:
                archive(name)
            else:
                public(name)
