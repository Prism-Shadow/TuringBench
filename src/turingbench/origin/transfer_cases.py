"""Package the blind writing transfer tests and the reply-to-card intervention."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from . import text_transfer as study
from . import writing
from .catalog import DATA, RESULTS, load_json, save_json, schema, sha256, vector
from .challenge_files import MODELS
from .challenge_generate import read_existing
from .common import read, write

HOME = DATA / "text-transfer"
RESULT = RESULTS / "text-transfer"
PRIVATE = study.GENERATIONS / "reconstruction"
HUMAN = "human"
SIDES = (HUMAN, *MODELS)


def independent():
    config = load_json(RESULT / "inputs.json")
    if config["private_inputs"] != sha256(study.TASKS):
        raise ValueError("Changed historical source")
    tasks = {r["case"]: r for r in study.jobs()}
    if len(tasks) != config["prompts"]:
        raise ValueError("Repeated id in transfer study")
    completed = {m: read_existing(m, tasks, study.GENERATIONS) for m in MODELS}
    for m, items in completed.items():
        if set(items) != set(tasks):
            raise ValueError("Expected every new task")
    version = {m: sha256(study.GENERATIONS / (m + ".jsonl")) for m in MODELS}
    return completed, version


def numeric(r, answers):
    c = r["case"]
    extra = {
        k: r[k] for k in ("case", "group", "page", "field", "explicit", "multiple", "history_mentions_target")
    }
    extra["duplicate"] = bool(r.get("factual_only"))
    extra["responses"] = {}

    def observed(text):
        return dict(
            old=study.includes(text, r["target"], r["field"]),
            new=study.includes(text, r["alternate"], r["field"]) if r["alternate"] is not None else None,
            present=bool(text.strip()),
            number_count=len(study.number(text)),
        )

    extra["responses"][HUMAN] = dict(native=observed(r["human"]))
    for name in MODELS:
        extra["responses"][name] = {}
        for kind in r["cards"]:
            output = answers[name][study.variant(c, kind)]
            extra["responses"][name][kind] = dict(**observed(output["answer"]), clipped=output["clipped"])
    return extra


def spans(r, outputs):
    c = r["case"]
    raw = {HUMAN: r["human"], **{k: outputs[k][c]["answer"] for k in MODELS}}
    texts = {name: v for name, v in raw.items() if v.strip()}
    views = {"native": texts}
    n = min(48, *(len(writing.TOKEN.findall(s)) for s in raw.values()))
    if n >= 3:
        views["equal"] = {k: writing.prefix(v, n) for k, v in texts.items()}
    return views


def pack():
    answers, version = independent()
    records = defaultdict(list)
    contents = defaultdict(list)
    cards = []
    for r in read(study.TASKS):
        c = r["case"]
        src = r["source"]
        if src == study.DIALOG:
            cards.append(numeric(r, answers))
        if r.get("factual_only"):
            continue
        columns = schema(r["domain"])["columns"]
        data = {k: r[k] for k in ("case", "group", "lang", "year")}
        data["page"] = r.get("page", r["group"])
        data["audit"] = {
            name: {k: answers[name][c][k] for k in ("clipped", "input_tokens", "tokens")} for name in MODELS
        }
        texts = spans(r, answers)
        data["views"] = {
            view: {m: vector(columns, writing.features(v)) for m, v in items.items()}
            for view, items in texts.items()
        }
        records[src].append(data)
        contents[src].append(dict(case=c, texts=texts))
    summaries = {}
    for src, rows in records.items():
        path = HOME / (src + ".jsonl.gz")
        raw = PRIVATE / (src + ".jsonl.gz")
        write(path, rows)
        write(raw, contents[src])
        summaries[src] = dict(
            rows=len(rows),
            private=sha256(raw),
            sha256=sha256(path),
            equal=sum("equal" in v["views"] for v in rows),
            generation={
                m: dict(
                    ok=sum(m in v["views"]["native"] for v in rows),
                    clipped=sum(v["audit"][m]["clipped"] for v in rows),
                    mean_tokens=mean(v["audit"][m]["tokens"] for v in rows),
                )
                for m in MODELS
            },
        )
        print(src, summaries[src], flush=True)
    path = HOME / "cards.jsonl.gz"
    write(path, cards)
    save_json(
        HOME / "index.json", dict(archives=summaries, cards=sha256(path), tasks=len(cards), outputs=version)
    )


def observations(name):
    path = HOME / (name + ".jsonl.gz")
    info = load_json(HOME / "index.json")
    meta = info["archives"][name]
    if meta["sha256"] != sha256(path):
        raise ValueError("Changed source")
    data = list(read(path))
    expected = load_json(RESULT / "inputs.json")["sources"][name]["n"]
    if len(data) != expected or len(data) != meta["rows"] or len({v["case"] for v in data}) != len(data):
        raise ValueError("Fewer tasks or duplicate responses")
    for r in data:
        if (
            HUMAN not in r["views"]["native"]
            or set(r["views"]["native"]) - set(SIDES)
            or any(set(v) != set(SIDES) for k, v in r["views"].items() if k == "equal")
            or r["year"] >= 2022
        ):
            raise ValueError("Invalid material")
    return data


def raw(name):
    file = PRIVATE / (name + ".jsonl.gz")
    if sha256(file) != load_json(HOME / "index.json")["archives"][name]["private"]:
        raise ValueError("Reconstruct the correct local passages")
    return {r["case"]: r["texts"] for r in read(file)}


def card_items():
    file = HOME / "cards.jsonl.gz"
    index = load_json(HOME / "index.json")
    if sha256(file) != index["cards"]:
        raise ValueError("Changed fact results")
    data = list(read(file))
    original = load_json(RESULT / "inputs.json")
    expected = original["sources"][study.DIALOG]
    kept = {q["case"] for q in observations(study.DIALOG)}
    if (
        len(data) != index["tasks"]
        or len(data) != expected["n"] + original["checks"]["repeat_factual_only"]
        or len({r["case"] for r in data}) != len(data)
        or {r["case"] for r in data if not r["duplicate"]} != kept
    ):
        raise ValueError("Missing dialogue number tasks")
    return data


if __name__ == "__main__":
    pack()
