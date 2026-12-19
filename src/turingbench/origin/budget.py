"""Post-hoc paired perturbation of generation limits. See BUDGET_PLAN.md."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import challenge_generate as generator
from . import quality, segments, short_inputs, short_study, writing
from .catalog import DATA, RESULTS, save_json, sha256
from .challenge_files import MODELS
from .common import dump, read, uid, write
from .local_generation import CONTEXT, server
from .metrics import paired

WORK = Path("work/budget")
SNAPSHOT = DATA / "challenge" / "budget.jsonl.gz"
CACHE = RESULTS / "text-transfer" / "budget"
VERSION = "output-limit-v1"
LABELS = ("repeat", "relaxed")


def messages(task, name, observed):
    short = generator.request(task, name)
    longer = min(1440, 3 * short["max_tokens"])
    if longer <= short["max_tokens"] or longer + observed["input_tokens"] >= CONTEXT:
        raise ValueError("Unexpected output budget")
    return {"repeat": short, "relaxed": dict(short, max_tokens=longer)}


def selected(name):
    from . import text_transfer

    tasks = {v["case"]: v for v in generator.jobs()}
    outputs = generator.read_existing(name, tasks)
    additions = {q["case"]: q for q in text_transfer.jobs()}
    extra = generator.read_existing(name, additions, text_transfer.GENERATIONS)
    if set(additions) != set(extra) or set(tasks) & set(additions):
        raise ValueError("Incomplete or overlapping supplemental prompts")
    for c, task in additions.items():
        if task["source"] != text_transfer.DIALOG:
            tasks[c] = task
            outputs[c] = extra[c]
    if tasks.keys() != outputs.keys():
        raise ValueError("Incomplete baseline generation")
    requested = {}
    for c, record in sorted(outputs.items()):
        if not record["clipped"] or tasks[c]["domain"] == "python":
            continue
        task = tasks[c]
        if task["domain"] not in writing.TEXT_DOMAINS:
            raise ValueError("Invalid domain")
        calls = messages(task, name, record)
        requested[c] = (task, record, calls, uid(VERSION, record, calls))
    return requested


def replay_one(chat, job):
    task, original, calls, signature = job
    c = task["case"]
    name = original["model"]
    order = LABELS if int(uid(VERSION, c, name), 16) % 2 == 0 else LABELS[::-1]
    raw = {}
    responses = {}
    for tag in order:
        result = chat(calls[tag])
        if "choices" not in result:
            raise RuntimeError("Generation failed")
        top = result["choices"][0]
        content = top["message"].get("content") or ""
        if "<think>" in content or "</think>" in content or top["finish_reason"] not in ("length", "stop"):
            raise ValueError("Invalid output")
        if result["usage"]["prompt_tokens"] != original["input_tokens"]:
            raise ValueError("Mismatched question tokens")
        raw[tag] = content
        responses[tag] = dict(
            text=generator.process(task, content),
            limit=calls[tag]["max_tokens"],
            clipped=top["finish_reason"] == "length",
            tokens=result["usage"]["completion_tokens"],
        )
    return dict(
        case=c,
        source=name,
        stamp=signature,
        content=responses,
        same=responses["repeat"]["text"] == original["answer"],
        prefix=bool(raw["repeat"].strip() and raw["relaxed"].startswith(raw["repeat"].rstrip())),
        long_first=order[0] == "relaxed",
    )


def saved(name, requested):
    path = WORK / (name + ".jsonl")
    records = {}
    if path.exists():
        for row in read(path):
            c = row["case"]
            if row["source"] != name or c in records or requested[c][-1] != row["stamp"]:
                raise ValueError("Unexpected or duplicate generation")
            records[c] = row
    return records


def generate(name):
    WORK.mkdir(parents=True, exist_ok=True)
    requested = selected(name)
    records = saved(name, requested)
    todo = [v for c, v in requested.items() if c not in records]
    print(name, len(records), "existing", len(todo), "new", flush=True)
    if not todo:
        return
    workers = 6 if name == "ministral14" else 8
    start = time.monotonic()
    with server(name, workers) as chat, ThreadPoolExecutor(max_workers=workers) as pool:
        with (WORK / (name + ".jsonl")).open("a", encoding="utf8", newline="\n") as f:
            for i, out in enumerate(pool.map(lambda r: replay_one(chat, r), todo), 1):
                f.write(dump(out) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(todo):
                    print(name, i, "/", len(todo), round(time.monotonic() - start, 1), flush=True)


def metadata():
    return dict(
        version=VERSION,
        rows=sha256(SNAPSHOT),
        reader=segments.VERSION,
        checkpoint=sha256(segments.ADAPTER / "adapter_model.safetensors"),
    )


def response(text, lang):
    clean = writing.clean(text)
    grams = quality.gram_ids(clean, 6 if lang == "zh" else 4)
    return dict(
        readable=bool(clean),
        units=len(writing.TOKEN.findall(clean)),
        end=bool(writing.END.search(clean)) if clean else None,
        recurrence=round(1 - len(set(grams)) / len(grams), 7) if grams else None,
    )


def prepare():
    from . import text_transfer
    from .fragments import tokenizer

    start = time.monotonic()
    tok = tokenizer()
    todo = {}
    items = []
    audit = []

    def register(d, v):
        key = segments.key(d, v)
        todo[key] = dict(domain=d, query=v)
        return key

    for name in MODELS:
        tasks = selected(name)
        generated = saved(name, tasks)
        if len(generated) != len(tasks):
            raise ValueError("Missing budget responses")
        for c, row in sorted(generated.items()):
            original = tasks[c][0]
            d = original["domain"]
            output = {k: row[k] for k in ("source", "case", "same", "prefix", "long_first")}
            output["archive"] = (
                original.get("source") if original.get("source") in text_transfer.ARCHIVES else "primary"
            )
            output.update({k: original[k] for k in ("group", "domain", "split", "lang")})
            views = {}
            for tag in LABELS:
                value = row["content"][tag]
                output[tag] = {k: value[k] for k in ("tokens", "limit", "clipped")}
                output[tag].update(response(value["text"], original["lang"]))
                if output[tag]["readable"]:
                    views[tag], _ = short_inputs.record(value["text"], d, tok, register, True)
            items.append(dict(case=c, y=name, views=views))
            audit.append(output)
    write(SNAPSHOT, audit)
    short_inputs.publish_tasks("limits", WORK / "limits", todo, items, metadata(), start)


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    short_inputs.score("limits", model, codec, device, batch, WORK, CACHE, metadata())


def estimate(values, key):
    out = paired(*zip(*values), ("limits", key), draws=1000, tests=False)
    out["repeat"] = out.pop("human")
    out["relaxed"] = out.pop("ai")
    out["relaxed_higher"] = out.pop("ai_higher")
    return out


def effects(rows):
    values = defaultdict(list)
    for row in rows:
        a, b = (row[k] for k in LABELS)
        for k in a.keys() & b.keys():
            if a[k] is not None and b[k] is not None:
                values[k].append((row["group"], a[k], b[k]))
    return {k: estimate(data, k) for k, data in sorted(values.items())}


def validate(rows, inference):
    from . import text_transfer, transfer_cases
    from .challenge_eval import records

    expected = {}
    for d in sorted(writing.TEXT_DOMAINS):
        for r in records(d):
            for model in MODELS:
                if r["audit"][model]["clipped"]:
                    expected[r["case"], model] = [d, r["group"], r["split"], r["lang"], "primary"]
    for archive, d in text_transfer.ARCHIVES.items():
        if archive == text_transfer.DIALOG:
            continue
        for r in transfer_cases.observations(archive):
            for model in MODELS:
                if r["audit"][model]["clipped"]:
                    expected[r["case"], model] = [d, r["group"], "external", r["lang"], archive]
    for r in rows:
        key = (r["case"], r["source"])
        if expected.pop(key) != [r[k] for k in ("domain", "group", "split", "lang", "archive")]:
            raise ValueError("Original selection changed")
        scores = inference.pop(key)
        for tag in LABELS:
            q = r[tag]
            if bool(q["readable"]) != (tag in scores):
                raise ValueError("Unexpected text scores")
            if tag in scores:
                score = scores[tag]
                if q["units"] != score["desc"][0]:
                    raise ValueError("Mismatched length")
                p, _, label, _ = short_study.evaluate("review", r["domain"], score)
                q.update(
                    reader_clipped=score["clipped"],
                    probability=p,
                    as_model=label == "model",
                    as_human=label == "human",
                    uncertain=label == "uncertain",
                )
        if r["relaxed"]["limit"] != min(1440, r["repeat"]["limit"] * 3):
            raise ValueError("Incorrect limit")
    if expected or inference:
        raise ValueError("Missing or extra samples")


def uncapped():
    from .challenge_eval import records

    out = []
    for d in sorted(writing.TEXT_DOMAINS):
        groups = defaultdict(list)
        for r in records(d):
            for m in MODELS:
                if not r["audit"][m]["clipped"]:
                    for k, vals in r["checks"].get(m, {}).items():
                        if None not in vals:
                            groups[r["split"], m, k].append((r["group"], *vals))
                    if "repeated" in r:
                        groups[r["split"], m, "bank"].append(
                            (r["group"], r["repeated"]["human"], r["repeated"][m])
                        )
        for (split, m, k), samples in sorted(groups.items()):
            result = paired(*zip(*samples), ("uncapped", d, m, k, split), draws=1000, tests=False)
            out.append(dict(domain=d, source=m, split=split, measure=k, **result))
    return out


def transitions(rows):
    def decision(reading):
        if not reading["readable"]:
            return "unreadable"
        (state,) = [k for k in ("as_model", "as_human", "uncertain") if reading[k]]
        return state

    return dict(Counter(decision(r["repeat"]) + "_to_" + decision(r["relaxed"]) for r in rows))


def report():
    data = list(read(SNAPSHOT))
    validate(data, short_inputs.inputs("limits", CACHE, metadata()))
    cells = defaultdict(list)
    for r in data:
        group = (r["source"], r["domain"], r["split"], r["archive"])
        cells[group].append(r)
    output = []
    for (model, d, split, archive), rows in sorted(cells.items()):
        strict = [r for r in rows if r["same"] and r["prefix"]]
        output.append(
            dict(
                source=model,
                archive=archive,
                domain=d,
                split=split,
                n=len(rows),
                groups=len({v["group"] for v in rows}),
                same=sum(r["same"] for r in rows),
                prefix=sum(r["prefix"] for r in rows),
                long_first=sum(r["long_first"] for r in rows),
                repeated_cap=sum(r["repeat"]["clipped"] for r in rows),
                relaxed_cap=sum(r["relaxed"]["clipped"] for r in rows),
                strict=len(strict),
                transitions=transitions(rows),
                all_effects=effects(rows),
                strict_effects=effects(strict),
            )
        )
        print(model, d, split, len(rows), len(strict), flush=True)
    save_json(CACHE / "summary.json", dict(n=len(data), cells=output, uncapped=uncapped()))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*MODELS, "prepare", "infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "prepare":
            prepare()
        elif a.stage == "infer":
            infer(a.device, a.batch)
        elif a.stage == "summary":
            report()
        else:
            generate(a.stage)
