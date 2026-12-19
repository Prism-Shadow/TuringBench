"""One-sentence interventions on historical next-turn choices, held out by date."""

from __future__ import annotations

import argparse
import math
from statistics import mean
from time import perf_counter

import numpy as np

from .agent_inputs import HOME, POLICIES, PREFIX, PROMPTS, PUBLIC, TURNS
from .agent_policy import Policy, query, revision
from .agent_study import records
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256
from .common import dump, read, uid, write
from .metrics import paired, roc

MODELS = ("q25", *POLICIES)
SENTENCES = {
    "wait": "Prefer waiting if the exchange belongs to someone else or there is nothing useful to add.",
    "neutral": "Consider the recent conversation and decide which of the two options fits the current situation best.",
    "short": "",
    "speak": "Prefer speaking if the exchange concerns your interests or there is anything useful you can add.",
}
VERSION = "one-sentence-v1"
OUT = DATA / "turn-prompts"
TRIALS = HOME / "turn-prompts"
BEFORE = "Everyone can respond. "
AFTER = "Do not answer the conversation.\n\n"


def intervention(row, version):
    item = query(row)
    stem, sep, history = item["text"].partition(AFTER)
    suffix = BEFORE + SENTENCES["wait"] + " "
    if not sep or not history or not stem.endswith(suffix) or item["options"] != ["wait", "speak now"]:
        raise ValueError("Unexpected conversation interface")
    new = SENTENCES[version]
    item["text"] = stem.removesuffix(suffix) + BEFORE + (new + " " if new else "") + sep + history
    return item


def tasks():
    seen = set()
    for r in read(PROMPTS):
        if r["domain"] not in TURNS:
            continue
        key = r["case"], r["index"]
        if key in seen or r["kind"] != "main":
            raise ValueError("Duplicate or masked task")
        seen.add(key)
        yield r


def tag(name):
    return uid(VERSION, name, revision(name), PREFIX, SENTENCES, sha256(PROMPTS))


def private(name):
    return TRIALS / (name + ".jsonl")


def infer(name):
    rows = list(tasks())
    key = tag(name)
    path = private(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = list(read(path)) if path.exists() else []
    for i, r in enumerate(saved):
        if (r["case"], r["index"], r["id"]) != (rows[i]["case"], rows[i]["index"], key):
            raise ValueError("Stale turn-taking runs")
    if len(saved) == len(rows):
        return
    start = perf_counter()
    policy = Policy(name)
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for i in range(len(saved), len(rows), 128):
            chunk = rows[i : i + 128]
            runs = {v: policy([intervention(r, v) for r in chunk]) for v in SENTENCES}
            for j, r in enumerate(chunk):
                forecasts = {v: runs[v][j] for v in SENTENCES}
                out.write(dump(dict(id=key, case=r["case"], index=r["index"], forecasts=forecasts)) + "\n")
            out.flush()
            print(name, i + len(chunk), len(rows), round(perf_counter() - start, 2), flush=True)


def valid(f):
    if (
        set(f) != {"agrees", "choice", "prob", "mass"}
        or f["choice"] not in (0, 1)
        or f["agrees"] not in (0, 1)
    ):
        raise ValueError("Bad decision")
    p = f["prob"]
    if (
        len(p) != 2
        or not all(0 <= a <= 1 for a in p)
        or not math.isclose(sum(p), 1, abs_tol=1e-6)
        or p[f["choice"]] < 0.5 - 1e-7
        or not 0 <= f["mass"] <= 1.00001
    ):
        raise ValueError("Bad probability")
    return [f["choice"], p[1], f["agrees"], f["mass"]]


def package():
    keys = {m: tag(m) for m in MODELS}
    lookup = {}
    for row, *outputs in zip(tasks(), *(read(private(m)) for m in MODELS), strict=True):
        case, index = row["case"], row["index"]
        group = {}
        for name, got in zip(MODELS, outputs, strict=True):
            if (got["id"], got["case"], got["index"]) != (keys[name], case, index) or set(
                got["forecasts"]
            ) != set(SENTENCES):
                raise ValueError("Turn mismatch")
            group[name] = {v: valid(f) for v, f in got["forecasts"].items()}
        lookup[case, index] = (row["actual"], group)
    index = {}
    for d in TURNS:
        out = []
        for w in records(d):
            choices = []
            for i, v in enumerate(w["decisions"]["main"]):
                actual, group = lookup.pop((w["case"], i))
                if (v["actual"], v["index"]) != (actual, i):
                    raise ValueError("Changed opportunity")
                choices.append(group)
            out.append(dict(case=w["case"], choices=choices))
        path = OUT / (d + ".jsonl.gz")
        write(path, out)
        index[d] = dict(sha256=sha256(path), base=sha256(PUBLIC / (d + ".jsonl.gz")), windows=len(out))
    if lookup:
        raise ValueError("Orphan opportunity")
    save_json(
        OUT / "index.json",
        dict(
            version=VERSION,
            sentences=SENTENCES,
            models={m: revision(m) for m in MODELS},
            domains=index,
            columns=["decision", "speak_score", "agrees", "valid_mass"],
        ),
    )


def aligned(d):
    index = load_json(OUT / "index.json")
    path = OUT / (d + ".jsonl.gz")
    spec = index["domains"][d]
    if (
        index["version"] != VERSION
        or index["sentences"] != SENTENCES
        or index["models"] != {m: revision(m) for m in MODELS}
        or spec["sha256"] != sha256(path)
        or spec["base"] != sha256(PUBLIC / (d + ".jsonl.gz"))
    ):
        raise ValueError("Stale prompt study")
    windows = []
    for r, w in zip(records(d), read(path), strict=True):
        actual = r["decisions"]["main"]
        if r["case"] != w["case"] or not len(actual) == len(w["choices"]) or not actual:
            raise ValueError("Misaligned conversation")
        windows.append((r["group"], actual, w["choices"]))
    if len(windows) != spec["windows"]:
        raise ValueError("Window count mismatch")
    return windows


def rate_diff(groups, left, right, key):
    diff = paired(groups, left, right, key, draws=2000, tests=False)
    return dict(diff=diff["diff"], interval=diff.get("interval"))


def evaluate(windows, m, v, key):
    groups, observed, control, candidate = [], [], [], []
    rows, previous = [], []
    for g, events, choices in windows:
        groups.append(g)
        observed.append(mean(e["actual"] for e in events))
        control.append(mean(q[m]["wait"][0] for q in choices))
        candidate.append(mean(q[m][v][0] for q in choices))
        for e, q in zip(events, choices, strict=True):
            choice, p, agree, mass = q[m][v]
            rows.append([e["actual"], choice, p, agree, mass, q[m]["wait"][0], q[m]["wait"][1]])
            if m in POLICIES and v == "wait":
                old = e["forecasts"][m]
                previous.append((choice != old["choice"], abs(p - old["prob"][1])))
    y, decision, score, agrees, mass, base, bscore = np.asarray(rows, float).T
    if set(y) != {0, 1} or not np.isfinite(np.asarray(rows)).all():
        raise ValueError("Single class or non-finite estimate")

    def avg(x):
        return float(np.mean(x))

    return dict(
        windows=len(windows),
        groups=len(set(groups)),
        opportunities=len(rows),
        window_rate=float(mean(candidate)),
        observed_window_rate=float(mean(observed)),
        minus_wait=rate_diff(groups, control, candidate, (key, "wait")),
        minus_observed=rate_diff(groups, observed, candidate, (key, "observed")),
        changed=avg(decision != base),
        wait_to_speak=int(((base == 0) & (decision == 1)).sum()),
        speak_to_wait=int(((base == 1) & (decision == 0)).sum()),
        score_mad=avg(np.abs(score - bscore)),
        mean_mass=avg(mass),
        agreement=avg(agrees),
        observed=int(y.sum()),
        chosen=int(decision.sum()),
        correct_speak=int((decision * y).sum()),
        when_speaking=avg(decision[y == 1]),
        when_silent=avg(decision[y == 0]),
        brier=avg((score - y) ** 2),
        mean_score=avg(score),
        score_auc=roc(y, score),
        previous=dict(changed=sum(z for z, _ in previous), score_mad=avg([p for _, p in previous]))
        if previous
        else None,
    )


def summary():
    out = {}
    for d in TURNS:
        windows = aligned(d)
        cols = schema(d)["columns"]
        train = [r["x"][0] for r in matrix(d, ["train"])]
        rate = sum(v[cols.index("n_speak")] for v in train) / sum(v[cols.index("n_events")] for v in train)
        y = np.array([e["actual"] for _, events, _ in windows for e in events])
        out[d] = dict(
            train_rate=rate,
            train_brier=float(((y - rate) ** 2).mean()),
            wait_brier=float(y.mean()),
            policies={m: {v: evaluate(windows, m, v, (d, m, v)) for v in SENTENCES} for m in MODELS},
        )
    save_json(RESULTS / "turn-prompts.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*MODELS, "package", "summary", "smoke"))
    stage = parser.parse_args().stage
    if stage == "smoke":
        rows = list(tasks())
        for r in rows:
            for v in SENTENCES:
                item = intervention(r, v)
                assert v != "wait" or item == query(r)
        print("Identical histories", len(rows))
    elif stage == "package":
        package()
    elif stage == "summary":
        summary()
    else:
        infer(stage)
