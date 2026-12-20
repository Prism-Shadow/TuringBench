"""Change exactly one final character in matched excerpts. Raw excerpts remain private."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import segments, short_inputs, writing
from .catalog import RESULTS, matrix, schema, sha256, vector
from .common import read

WORK = Path("work/ending")
CACHE = RESULTS / "ending"
VERSION = "ending-1"
PAIRS = ("human", "ai")
VIEWS = ("bare", "stop")
REPLAY = "extended"
PANELS = (*sorted(writing.TEXT_DOMAINS), REPLAY)


def label(panel):
    if panel not in PANELS:
        raise ValueError("Unknown panel")
    return "ending-" + panel


def metadata(panel):
    from . import budget

    return dict(
        version=VERSION,
        reader=segments.VERSION,
        adapter=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        panels={d: schema(d)["sha256"] for d in sorted(writing.TEXT_DOMAINS) if panel in (d, REPLAY)},
        replay=sha256(budget.SNAPSHOT) if panel == REPLAY else None,
    )


def matched(a, b, lang, cap):
    if lang not in ("en", "zh") or cap < 1:
        raise ValueError("Unexpected language or length")
    mark = "。" if lang == "zh" else "."
    sides = [writing.clean(v) for v in (a, b)]
    units = [list(writing.TOKEN.finditer(t)) for t in sides]
    n = min(cap, len(units[0]), len(units[1]))
    if not n:
        return 0, {}
    out = {}
    for key, text, tokens in zip(PAIRS, sides, units, strict=True):
        plain = text[: tokens[n - 1].end()]
        out[key] = {"bare": plain, "stop": plain + mark}
    return n, out


def primary(panel):
    pos = schema(panel)["columns"].index("units")
    for r in matrix(panel, ["test"]):
        a, b = (v[pos] for v in r["x"])
        yield dict(
            case=r["case"],
            domain=panel,
            archive="original",
            split="test",
            lang=r["lang"],
            source="original",
            group=r["group"],
            units=min(48, a, b),
        )


def extended():
    from . import budget, text_transfer, transfer_cases

    wanted = list(read(budget.SNAPSHOT))
    human = {}
    for d in sorted({r["domain"] for r in wanted}):
        pos = schema(d)["columns"].index("units")
        for item in matrix(d, ("test", "external")):
            human[item["case"]] = (
                d,
                item["group"],
                item["split"],
                item["lang"],
                "primary",
                item["x"][0][pos],
            )
    for name, d in text_transfer.ARCHIVES.items():
        if name == text_transfer.DIALOG:
            continue
        pos = schema(d)["columns"].index("units")
        for r in transfer_cases.observations(name):
            human[r["case"]] = (
                d,
                r["group"],
                "external",
                r["lang"],
                name,
                r["views"]["native"]["human"][pos],
            )
    for item in wanted:
        fields = {k: item[k] for k in ("domain", "group", "split", "lang", "archive")}
        *ref, n = human[item["case"]]
        if ref != list(fields.values()):
            raise ValueError("Invalid extended sample")
        count = min(192, n, item["repeat"]["units"], item["relaxed"]["units"])
        yield dict(case=item["case"], source=item["source"], units=count, **fields)


def material(panel):
    if panel != REPLAY:
        from .fragments import pairs

        expected = {r["case"]: r for r in primary(panel)}
        cols = schema(panel)["columns"]
        originals = {r["case"]: r for r in matrix(panel, ["test"])}
        for row in pairs(panel):
            if row["split"] != "test":
                continue
            orig = originals.pop(row["case"])
            info = expected.pop(row["case"])
            if any(row[k] != info[k] for k in ("domain", "split", "lang", "group")) or any(
                vector(cols, writing.features(row[key])) != target
                for key, target in zip(PAIRS, orig["x"], strict=True)
            ):
                raise ValueError("Different original pair")
            yield info, row["human"], row["ai"], 48
        if expected or originals:
            raise ValueError("Missing original pairs")
        return
    from . import budget

    expected = {(r["case"], r["source"]): r for r in extended()}
    for source in budget.MODELS:
        tasks = budget.selected(source)
        records = budget.saved(source, tasks)
        for case, z in sorted(records.items()):
            info = expected.pop((case, source))
            row = tasks[case][0]
            if any(row[k] != info[k] for k in ("domain", "split", "group", "lang")):
                raise ValueError("Different task")
            relaxed = z["content"]["relaxed"]["text"]
            cap = budget.response(z["content"]["repeat"]["text"], row["lang"])["units"]
            yield info, row["human"], relaxed, min(192, cap)
    if expected:
        raise ValueError("Missing supplementary pairs")


def prepare(panel):
    from .fragments import tokenizer

    start = time.monotonic()
    tok = tokenizer()
    destinations = {}
    items = []

    def register(domain, problem):
        k = segments.key(domain, problem)
        destinations[k] = dict(domain=domain, query=problem)
        return k

    total = 0
    for info, a, b, cap in material(panel):
        total += 1
        n, sides = matched(a, b, info["lang"], cap)
        if n != info["units"]:
            raise ValueError("Changed matching point")
        if not n:
            continue
        views = {}
        for side, texts in sides.items():
            for name, t in texts.items():
                q, _ = short_inputs.record(t, info["domain"], tok, register, True)
                if q["desc"][0] != n or q["desc"][2] != int(name == "bare"):
                    raise ValueError("Unexpected endpoint")
                views[side + "_" + name] = q
            first, second = (views[side + "_" + v] for v in VIEWS)
            # Release only the equality of the two reader inputs, never hashes of individual prompts.
            first["same_input"] = first["query"] == second["query"]
        items.append(dict(case=info["case"], y=info["source"], views=views))
    key = label(panel)
    print("coverage", key, len(items), total, flush=True)
    short_inputs.publish_tasks(key, WORK / key, destinations, items, metadata(panel), start)


def infer(panels, device, batch, threads):
    import torch

    from .direct import model_for

    torch.set_num_threads(threads)
    model, codec = model_for(device)
    for panel in panels:
        short_inputs.score(label(panel), model, codec, device, batch, WORK, CACHE, metadata(panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer"])
    parser.add_argument("panels", nargs="*")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    panels = args.panels or list(PANELS)
    if any(panel not in PANELS for panel in panels):
        parser.error("Unknown panel")
    if args.stage == "prepare":
        for p in panels:
            prepare(p)
    else:
        infer(panels, args.device, args.batch, args.threads)
