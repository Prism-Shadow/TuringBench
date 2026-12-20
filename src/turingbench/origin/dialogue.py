"""Independent 2020 human judgments of topical and persona-based dialogue responses."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations

import numpy as np

from .catalog import DATA, RESULTS, load_json, save_json, schema, vector
from .common import RAW, read, uid, write
from .metrics import adjust_bh, paired
from .writing import TOKEN, clean, features

DOMAIN = "context-recall"
SETS = {
    "pc": ("KV-MemNN", "Seq2Seq", "Language Model"),
    "tc": (
        "Argmax Decoding",
        "Nucleus Decoding (p = 0.3)",
        "Nucleus Decoding (p = 0.5)",
        "Nucleus Decoding (p = 0.7)",
    ),
}
HUMANS = ("Original Ground Truth", "New Human Generated")
MEASURES = {
    "Understandable": (0, 1),
    "Natural": (1, 3),
    "Maintains Context": (1, 3),
    "Engaging": (1, 3),
    "Uses Knowledge": (0, 1),
    "Overall": (1, 5),
}
METADATA = RESULTS / "dialog-samples.json"
QUALITY = RESULTS / "dialog-ratings.json"


def normalize(value):
    return "".join(TOKEN.findall(clean(value).lower()))


def inputs(dataset):
    archive = load_json(RAW / "dialog" / (dataset + "_usr_data.json"))
    if len(archive) != 60 or len({r["context"] for r in archive}) != 60:
        raise ValueError("Unexpected set of prompts")
    for i, r in enumerate(archive):
        if len(set(r["annotators"])) != 3 or len(r["annotators"]) != 3:
            raise ValueError("Need three different raters")
        group = uid("usr", dataset, i)
        responses = {v["model"]: v for v in r["responses"]}
        expected = HUMANS + SETS[dataset]
        if sorted(responses) != sorted(expected) or len(responses) != len(r["responses"]):
            raise ValueError("Missing dialog system or repeated record")
        for system in expected:
            record = responses[system]
            scores = {key: record[key] for key in MEASURES}
            for key, (low, high) in MEASURES.items():
                vals = scores[key]
                if len(vals) != 3 or any(not low <= v <= high for v in vals):
                    raise ValueError("Unexpected rating")
            yield dict(
                case=uid("usr", dataset, i, system),
                group=group,
                source_row=i,
                system=system,
                human=system in HUMANS,
                year=2020,
                ratings=scores,
                text=record["response"],
            )


def path(dataset):
    return DATA / "human-ratings" / ("usr-" + dataset + ".jsonl.gz")


def extract():
    training = {
        normalize(r[side])
        for r in read("work/text.jsonl.gz")
        if r["split"] == "train"
        for side in ("human", "ai")
    }
    columns = schema(DOMAIN)["columns"]
    out = {}
    for name in SETS:
        pool = load_json(RAW / "dialog" / (name + "_usr_data.json"))
        judges = {str(j) for r in pool for j in r["annotators"]}
        cases = []
        for r in inputs(name):
            t = r.pop("text")
            r["train_overlap"] = normalize(t) in training
            r["x"] = vector(columns, features(t))
            cases.append(r)
        write(path(name), cases)
        out[name] = dict(
            cases=len(cases),
            unique_contexts=len({r["group"] for r in cases}),
            readers=len(judges),
            matched_training=sum(r["train_overlap"] for r in cases),
            responses=dict(Counter(r["system"] for r in cases)),
        )
    save_json(METADATA, out)


def compare(name):
    rows = list(read(path(name)))
    systems = HUMANS + SETS[name]
    records = []
    for key, rating_range in MEASURES.items():
        values = np.array([r["ratings"][key] for r in rows], dtype=float)
        if not all(r["system"] == systems[i % len(systems)] for i, r in enumerate(rows)):
            raise ValueError("Unpaired systems")
        ratings = values.mean(axis=1).reshape(-1, len(systems))
        groups = [q["group"] for q in rows[:: len(systems)]]
        if groups != list(dict.fromkeys(q["group"] for q in rows)) or len(groups) != 60:
            raise ValueError("Missing prompt")
        h = ratings[:, :2].mean(axis=1)
        m = ratings[:, 2:].mean(axis=1)
        metric = paired(groups, h, m, ("usr", name, key), draws=5000)
        scores = ratings.mean(axis=0)
        by_model = {system: float(v) for system, v in zip(systems, scores, strict=True)}
        exact = [float((values[:, i] == values[:, j]).mean()) for i, j in combinations(range(3), 2)]
        checks = {
            s: paired(groups, ratings[:, i], m, ("usr", name, key, s), draws=2500, tests=False)
            for i, s in enumerate(HUMANS)
        }
        agreement = dict(complete=float(np.mean(np.ptp(values, axis=1) == 0)), pair=float(np.mean(exact)))
        records.append(
            dict(
                dataset=name,
                measure=key,
                rating_range=list(rating_range),
                **metric,
                systems=by_model,
                human_reference=checks,
                agreement=agreement,
            )
        )
    return records


def summarize():
    all_rows = [r for name in SETS for r in compare(name)]
    adjust_bh(all_rows)
    print("USR", len(all_rows), "corrected", sum(r["q"] < 0.05 for r in all_rows))
    for r in all_rows:
        print(r["dataset"], r["measure"], *[round(r[k], 4) for k in ("human", "ai", "q")])
    save_json(QUALITY, dict(data=load_json(METADATA), comparisons=all_rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("extract", "summary"))
    if p.parse_args().step == "extract":
        extract()
    else:
        summarize()
