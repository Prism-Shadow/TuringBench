"""Answer overlap, abstentions and evidence controls using unchanged reading models."""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import mean

import numpy as np

from .catalog import RESULTS, save_json
from .challenge_generate import MODELS, OUTPUT, read_existing
from .common import read, write
from .grounded import PREPARED, PUBLISHED, SETS, case_id, jobs, norm, tokens
from .metrics import interval, weights

OUTPUTS = OUTPUT / "grounded"
NO_ANSWER = "NO_ANSWER"
LOOSE = {
    "noanswer",
    "notanswerable",
    "unanswerable",
    "unknown",
    "notprovided",
    "insufficientinformation",
    "无法回答",
    "无答案",
    "未提及",
    "无法确定",
    "没有答案",
    "没有提供答案",
    "资料中未提及",
    "段落中未提及",
    "文中未提及",
    "未提供",
}


def f1(a, b):
    if not a or not b:
        return 0.0
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def compare(answers, returned):
    """The same n-1 references score the held annotator and the generated response."""
    if len(answers) < 3:
        raise ValueError("At least three string annotations required")
    refs = [tokens(a) for a in answers]
    out = tokens(returned)
    scored = {"human_em": [], "model_em": [], "human_f1": [], "model_f1": []}
    for i, held in enumerate(refs):
        others = refs[:i] + refs[i + 1 :]
        for candidate, s in ((held, "human"), (out, "model")):
            scored[s + "_em"].append(float(candidate in others))
            scored[s + "_f1"].append(max(f1(candidate, y) for y in others))
    row = {k: mean(v) for k, v in scored.items()}
    for k in ("em", "f1"):
        row["difference_" + k] = row["model_" + k] - row["human_" + k]
    row["match_random"] = mean(a == returned for a in answers)
    row["error_floor"] = row["match_random"] / 2
    row["match_any"] = float(returned in answers)
    return row


def measurement(v, k, answer):
    response = answer["answer"].strip()
    empty = not response
    abstain = response == NO_ANSWER
    broad = norm(response) in LOOSE
    offered = not empty and not abstain
    quote = offered and response in v["passages"][k]
    info = dict(
        empty=empty,
        clipped=answer["clipped"],
        abstain=abstain,
        abstain_broad=broad,
        returned=offered,
        literal_span=quote,
        outside_span=offered and not quote,
    )
    if v["impossible"]:
        info["copied_lure"] = offered and response in v["lures"]
        info["normalized_lure"] = (
            offered and bool(tokens(response)) and any(tokens(response) == tokens(s) for s in v["lures"])
        )
    else:
        content = response if offered else ""
        info["reproduced"] = offered and tokens(content) in [tokens(a) for a in v["answers"]]
        if k == "base":
            info.update(compare(v["answers"], content))
    return {a: round(float(b), 9) for a, b in info.items()}


def package():
    jobs_by_id = {r["case"]: r for r in jobs()}
    saved = {s: read_existing(s, jobs_by_id, OUTPUTS) for s in MODELS}
    if any(set(g) != set(jobs_by_id) for g in saved.values()):
        raise ValueError("Missing reading results")

    def records():
        for r in read(PREPARED):
            systems = {}
            for s in MODELS:
                systems[s] = {k: measurement(r, k, saved[s][case_id(r, k)]) for k in r["passages"]}
            lengths = {k: len(v) for k, v in r["passages"].items()}
            yield dict(
                item=r["item"],
                dataset=r["dataset"],
                group=r["group"],
                impossible=r["impossible"],
                annotations=len(r["answers"]),
                lures=len(r["lures"]),
                characters=lengths,
                systems=systems,
            )

    write(PUBLISHED, records())


def estimates(groups, data, seed, draws=2000):
    keys = sorted(data[0])
    if not all(sorted(r) == keys for r in data) or not keys:
        raise ValueError("Inconsistent conditions")
    X = np.array([[v[k] for k in keys] for v in data], float)
    if not np.isfinite(X).all() or len(groups) != len(X):
        raise ValueError("Invalid numerics")
    levels, ix = np.unique(groups, return_inverse=True)
    counts = np.bincount(ix)
    totals = np.zeros((len(levels), len(keys)), float)
    np.add.at(totals, ix, X)
    if len(levels) < 2:
        raise ValueError("Insufficient groups")
    sims = np.vstack([(w @ totals) / (w @ counts)[:, None] for w in weights(len(levels), draws, seed)])
    return {
        k: dict(mean=float(col.mean()), interval=interval(dist))
        for k, col, dist in zip(keys, X.T, sims.T, strict=True)
    }


def analyze(rows, name, condition):
    selected = [
        r
        for r in rows
        if r["dataset"] == name
        and r["impossible"] == (condition == "impossible")
        and (condition != "edit" or "removed" in r["characters"])
    ]
    if not selected:
        return
    g = [r["group"] for r in selected]
    out = dict(
        dataset=name,
        condition=condition,
        questions=len(g),
        groups=len(set(g)),
        references=sum(r["annotations"] for r in selected),
        with_lure=sum(r["lures"] > 0 for r in selected),
        systems={},
    )
    if condition == "edit":
        out["deleted_characters"] = {
            k: mean(r["characters"]["base"] - r["characters"][k] for r in selected)
            for k in ("removed", "placebo")
        }
    for model in MODELS:
        values = []
        for row in selected:
            t = row["systems"][model]
            if condition == "edit":
                entries = {}
                for c in t["removed"]:
                    for k in ("base", "removed", "placebo"):
                        entries[k + "_" + c] = t[k][c]
                    entries["contrast_" + c] = t["removed"][c] - t["placebo"][c]
                values.append(entries)
            else:
                values.append(t["base"])
        result = estimates(g, values, ("read", name, condition))
        out["systems"][model] = result
        main = {"impossible": "abstain", "edit": "contrast_abstain", "base": "difference_f1"}[condition]
        print(name, condition, len(g), model, main, round(result[main]["mean"], 4), flush=True)
    return out


def report():
    from threadpoolctl import threadpool_limits

    rows = list(read(PUBLISHED))
    with threadpool_limits(1):
        data = [r for name in SETS for c in ("base", "impossible", "edit") if (r := analyze(rows, name, c))]
    save_json(RESULTS / "grounded.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("package", "summary"))
    a = p.parse_args()
    (package if a.stage == "package" else report)()
