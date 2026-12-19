"""Private cohort preparation and frozen text inference on historical course submissions.

Do not publish the scratch directory, score caches, response keys or question mappings.
"""

from __future__ import annotations

import argparse
import csv
import gc
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from . import classify, segments, short_inputs, writing
from .catalog import load_json, save_json, sha256
from .common import RAW, read, uid, write
from .routes import ROUTES

VERSION = "learner-1"
ROOT = RAW / "pelic"
BASE = Path("work/learner")
CACHE = BASE / "scores"
SCHEDULE = BASE / "assignments.jsonl.gz"
INFO = BASE / "selection.json"
DOMAIN = "personal-essay"
LEVELS = (3, 4, 5)
GENRES = {"1": "paragraph", "4": "essay"}
PARTS = tuple(f"submissions-{i:02}" for i in range(12))
UNITS = 96


def source(name):
    with (ROOT / (name + ".csv")).open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def lookup(name, identifier):
    result = {}
    for r in source(name):
        code = r[identifier]
        if code in result:
            raise ValueError("Repeated catalogue item")
        result[code] = r
    return result


def usable(work):
    editions = sorted(work, key=lambda s: s["v"])
    series = [e["v"] for e in editions]
    if len(set(series)) != len(series):
        return "duplicates"
    if series != list(range(1, len(series) + 1)) or max(series) > 3:
        return "edition_gap"
    dates = [e["date"] for e in editions]
    if dates != sorted(dates) or not all(2005 <= v.year <= 2012 for v in dates):
        return "date"
    if any(not writing.TOKEN.search(writing.clean(e["text"])) or len(e["text"]) > 20000 for e in editions):
        return "text"
    return None


def collect():
    csv.field_size_limit(2**22)
    courses = lookup("course", "course_id")
    prompts = lookup("question", "question_id")
    slots = defaultdict(list)
    counts = Counter()
    for row in source("answer"):
        counts["archive"] += 1
        course, task, person = row["course_id"], row["question_id"], row["anon_id"]
        details = courses[course]
        if task not in prompts:
            counts["no_task_record"] += 1
            if details["class_id"] == "w":
                raise ValueError("Unresolved writing assignment")
            continue
        if details["class_id"] != "w" or prompts[task]["question_type_id"] not in GENRES:
            continue
        counts["writing"] += 1
        if int(details["level_id"]) not in LEVELS:
            counts["other_level"] += 1
            continue
        if not person:
            raise ValueError("Missing writer key")
        slots[person, course, task].append(
            dict(text=row["text"], v=int(row["version"]), date=datetime.fromisoformat(row["created_date"]))
        )
    records = []
    omissions = Counter()
    omitted_versions = Counter()
    years = Counter()
    for (person, course, task), items in slots.items():
        issue = usable(items)
        if issue:
            omissions[issue] += 1
            omitted_versions[issue] += len(items)
            continue
        items.sort(key=lambda s: s["v"])
        years.update(str(e["date"].year) for e in items)
        case = uid(VERSION, person, course, task)
        first, last = items[0]["text"], items[-1]["text"]
        selected = [first] if len(items) == 1 else [first, last]
        doses = []
        for text in selected:
            if text.lstrip().startswith("{") or re.search(
                r"(?m)^\s*(?:async\s+)?(?:def |class |from [\w.]+ import |import \w+)", text
            ):
                if classify.text_observation(text)[0] not in writing.TEXT_DOMAINS:
                    raise ValueError("Non-prose automatic route")
            doses.append("ANON_" in text)
        records.append(
            dict(
                case=case,
                writer=uid(VERSION, "group", person),
                task=uid(VERSION, "prompt", task),
                level=int(courses[course]["level_id"]),
                genre=GENRES[prompts[task]["question_type_id"]],
                versions=len(items),
                marker=doses,
                changed=writing.clean(first) != writing.clean(last),
                partition=PARTS[int(case[:8], 16) % len(PARTS)],
                texts=selected,
            )
        )
    records.sort(key=lambda r: r["case"])
    if len({r["case"] for r in records}) != len(records):
        raise ValueError("Duplicate submission")
    totals = dict(
        records=counts,
        assignments=len(slots),
        excluded=omissions,
        excluded_versions=omitted_versions,
        kept=len(records),
        writers=len({r["writer"] for r in records}),
        tasks=len({r["task"] for r in records}),
        versions={str(n): v for n, v in Counter(r["versions"] for r in records).items()},
        years=years,
    )
    return records, totals


@lru_cache(maxsize=1)
def signature():
    return dict(
        version=VERSION,
        inputs={k: sha256(ROOT / (k + ".csv")) for k in ("answer", "question", "course")},
        reference=short_inputs.fingerprint(DOMAIN),
        route=sha256(ROUTES / "text.npy"),
        routing=sha256(ROUTES / "text.json"),
        width=UNITS,
    )


def sample(item, tok, tasks):
    def register(d, problem):
        k = segments.key(d, problem)
        tasks[k] = dict(domain=d, query=problem)
        return k

    records = []
    details = []
    for j, text in enumerate(item["texts"]):
        domain, _, top, raw = classify.text_observation(text)
        if raw != text or not top or domain not in writing.TEXT_DOMAINS:
            raise ValueError("Unknown text route")
        auto, _ = short_inputs.record(text, domain, tok, register, True)
        fixed = short_inputs.record(text, DOMAIN, tok, register, True)[0] if domain != DOMAIN else "auto"
        units = auto["desc"][0]
        views = dict(auto=auto, fixed=fixed)
        if units >= UNITS:
            clean = writing.clean(text)
            pos = list(writing.TOKEN.finditer(clean))[UNITS - 1].end()
            rec = short_inputs.record(clean[:pos], DOMAIN, tok, register, True)[0]
            if rec["desc"][0] != UNITS:
                raise ValueError("Changed fixed-length measurement")
            views["prefix"] = rec
        details.append(dict(domain=domain, confidence=top[0]["probability"], units=units))
        records.append(dict(case=item["case"], y=j, views=views))
    return dict(**{k: v for k, v in item.items() if k != "texts"}, routes=details), records


def prepare():
    from .fragments import tokenizer

    assignments, summary = collect()
    print("historical submissions", summary, flush=True)
    tok = tokenizer()
    ledger = []
    deps = signature()
    for part in PARTS:
        started = time.monotonic()
        tasks = {}
        out = []
        for item in assignments:
            if item["partition"] == part:
                meta, runs = sample(item, tok, tasks)
                ledger.append(meta)
                out.extend(runs)
        short_inputs.publish_tasks(part, BASE / part, tasks, out, deps, started)
        del tasks, out
        gc.collect()
    write(SCHEDULE, ledger)
    info = dict(signature=deps, cohort=summary, sha256=sha256(SCHEDULE))
    save_json(INFO, info)


def verify():
    info = load_json(INFO)
    if signature() != info["signature"] or sha256(SCHEDULE) != info["sha256"]:
        raise ValueError("Changed historical inputs")
    return info


def infer(device, batch):
    import torch

    from .direct import model_for

    deps = verify()["signature"]
    torch.set_num_threads(4)
    model, codec = model_for(device)
    for part in PARTS:
        short_inputs.score(part, model, codec, device, batch, BASE, CACHE, deps)


def passages():
    info = verify()
    count = 0
    for part in PARTS:
        lookup = short_inputs.inputs(part, CACHE, info["signature"])
        for row in read(SCHEDULE):
            if row["partition"] == part:
                entries = [lookup.pop((row["case"], j)) for j in range(len(row["routes"]))]
                yield row, entries
                count += 1
        if lookup:
            raise ValueError("Unmatched readings")
    if count != info["cohort"]["kept"]:
        raise ValueError("Missing assignments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=36)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        infer(args.device, args.batch)
