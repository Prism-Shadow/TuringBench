"""Unseen sessions and matched prompt interventions using the historical CrossWOZ train archive."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import challenge_generate, segments, short_inputs, text_transfer, writing
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, uid, write
from .routes import ROUTES, text_route

WORK = Path("work/service-check")
INPUTS = WORK / "tasks.jsonl.gz"
GENERATIONS = WORK / "answers"
HOME = DATA / "text-transfer"
META = HOME / "service.json"
OUTPUT = HOME / "service.jsonl.gz"
RESULT = RESULTS / "text-transfer" / "service"
D = "context-recall"
TAG = "dialogues"
VERSION = "travel-prompt-v1"
HUMAN = "human"
LIMIT = 1200
REGULAR = "standard"
SHORT = "concise"
REPEAT = "repeat"


def history_id():
    from .common import RELEASE

    name = "audit-text/train.json.zip"
    meta = next(r for r in read(RELEASE / "sources" / "files.jsonl.gz") if r["name"] == name)
    if meta["sha256"] != sha256(text_transfer.ROOT / "train.json.zip"):
        raise ValueError("Historical archive differs from manifest")
    return meta["sha256"]


def select(raw):
    by_page = defaultdict(list)
    for r in raw:
        by_page[r["page"]].append(r)
    out = [min(v, key=lambda r: uid(VERSION, "turn", r["case"])) for v in by_page.values()]
    out.sort(key=lambda r: uid(VERSION, "sample", r["page"]))
    return len(out), out[:LIMIT]


def prepare():
    digest = history_id()
    old = [r for r in read(text_transfer.TASKS) if r["source"] == text_transfer.DIALOG]
    if len(old) != 445:
        raise ValueError("Changed comparison set")
    previous = {r["group"] for r in old}
    used = {r["case"] for r in old}
    seen = {text_transfer.fingerprint(t) for t in text_transfer.originals()}
    seen.update(text_transfer.fingerprint(r["human"]) for r in old)
    counts = Counter()
    raw = list(text_transfer.conversations(counts, ("train",)))
    pages, rows = select(raw)
    if (
        counts["sessions"] != 5012
        or set(r["case"] for r in rows) & used
        or len({r["case"] for r in rows}) != len(rows)
        or any(r["split"] != "external" for r in rows)
    ):
        raise ValueError("Inconsistent selection")
    for r in rows:
        code = text_transfer.fingerprint(r["human"])
        r["strict"] = bool(code and code not in seen)
        r["new_staff"] = r["group"] not in previous
        seen.add(code)
    stats = dict(
        eligible=len(raw),
        pages=pages,
        sessions=counts["sessions"],
        counts=dict(counts),
        study=len(rows),
        strict=sum(r["strict"] for r in rows),
        groups=len({r["group"] for r in rows}),
        new_groups=len({r["group"] for r in rows if r["new_staff"]}),
        new_staff_tasks=sum(r["new_staff"] for r in rows),
    )
    write(INPUTS, rows)
    save_json(
        META,
        dict(
            version=VERSION,
            source=digest,
            original=sha256(text_transfer.TASKS),
            inputs=sha256(INPUTS),
            stats=stats,
        ),
    )
    print(stats, flush=True)


def kinds(m):
    if m not in MODELS:
        raise ValueError("Unknown response model")
    return (REGULAR, SHORT, REPEAT) if m == "qwen9" else (REGULAR, SHORT)


def request(r, kind):
    if kind not in (REGULAR, SHORT, REPEAT):
        raise ValueError("Unknown prompt condition")
    text = text_transfer.dialogue_prompt(r["context"], r["cards"]["native"])
    if kind == SHORT:
        if "尽量在80字以内" not in text:
            raise ValueError("Unexpected instruction")
        text = text.replace("尽量在80字以内", "尽量在15字以内", 1)
    seed = r["case"] if kind != REPEAT else uid(VERSION, "second", r["case"])
    return dict(
        case=uid(VERSION, kind, r["case"]),
        source=text_transfer.DIALOG,
        domain=D,
        task="travel",
        instruction=text,
        sample_seed=seed,
        max_tokens=128,
    )


def subjects():
    spec = load_json(META)
    if spec["version"] != VERSION or spec["inputs"] != sha256(INPUTS):
        raise ValueError("Rebuild private tasks")
    return list(read(INPUTS))


def jobs(m):
    for r in subjects():
        for kind in kinds(m):
            yield request(r, kind)


def signature():
    return dict(
        archive=sha256(OUTPUT),
        selection=sha256(META),
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        route=[sha256(ROUTES / x) for x in ("text.json", "text.npy")],
        version=VERSION,
        reader=segments.VERSION,
    )


def key(m, kind):
    return m + "-" + kind


def collection(r, answers):
    yield HUMAN, r["human"], {}
    for model in MODELS:
        for kind in kinds(model):
            info = answers[model].pop(request(r, kind)["case"])
            yield (
                key(model, kind),
                info["answer"],
                {k: info[k] for k in ("tokens", "input_tokens", "clipped")},
            )


def package():
    from .fragments import tokenizer

    start = time.monotonic()
    answers = {}
    for model in MODELS:
        todo = {r["case"]: r for r in jobs(model)}
        found = challenge_generate.read_existing(model, todo, GENERATIONS)
        if set(found) != set(todo):
            raise ValueError("Missing completion")
        answers[model] = found
    tok = tokenizer()
    measurements = []
    requests = []
    tasks = {}

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    for r in subjects():
        data = {
            k: r[k]
            for k in ("case", "group", "page", "year", "strict", "new_staff", "field", "multiple", "explicit")
        }
        data["sides"] = {}
        for k, text, extras in collection(r, answers):
            present = bool(text.strip())
            units = len(writing.TOKEN.findall(text))
            item = dict(
                **extras,
                units=units,
                characters=len(text),
                present=present,
                hit=text_transfer.includes(text, r["target"], r["field"]),
            )
            info = {}
            if present:
                best = text_route(text)[0]
                item["route"] = best
                if best["domain"] not in writing.TEXT_DOMAINS:
                    raise ValueError("Unexpected auto-selected reader")
                # The prefix study uses exactly the published punctuation/slicing rule.
                for name, domain, t in (
                    ("native", D, text),
                    ("auto", best["domain"], text),
                    ("prefix", D, writing.prefix(text, 15) if units > 15 else text),
                ):
                    info[name], _ = short_inputs.record(t, domain, tok, register, True)
            data["sides"][k] = item
            requests.append(dict(case=r["case"], y=k, views=info))
        measurements.append(data)
    if any(answers.values()):
        raise ValueError("Unused answers")
    write(OUTPUT, measurements)
    receipts = {m: sha256(GENERATIONS / (m + ".jsonl")) for m in MODELS}
    save_json(
        HOME / "service-answers.json", dict(models=receipts, measurements=sha256(OUTPUT), inputs=sha256(META))
    )
    short_inputs.publish_tasks(TAG, WORK / TAG, tasks, requests, signature(), start)


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    short_inputs.score(TAG, model, codec, device, batch, WORK, RESULT, signature())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "package", "infer"))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.stage == "infer":
        infer(a.device, a.batch)
    elif a.stage == "prepare":
        prepare()
    else:
        package()
