"""Export held-out multi-generator diagnostics without the raw prompts and completions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from . import programs, quality, semantic, writing
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .challenge_files import FILES, MODELS
from .challenge_generate import OUTPUT, jobs, read_existing
from .classify import observed_language
from .common import read, rng, uid, write
from .join_text import HOLDOUT

DOMAINS = sorted(writing.TEXT_DOMAINS | {"python"})
SIDES = ("human", "ai", *MODELS)
ROOT = DATA / "challenge"
PRIVATE = OUTPUT / "merged.jsonl.gz"
TEXT_CHECKS = OUTPUT / "semantic.jsonl.gz"
CODE_CHECKS = OUTPUT / "checks.jsonl.gz"


def merge():
    todo = {r["case"]: r for r in jobs()}
    answers = {k: read_existing(k, todo) for k in MODELS}
    if not all(set(answers[k]) == set(todo) for k in MODELS):
        raise ValueError("Missing generation(s)")
    by_domain = defaultdict(Counter)

    def joined():
        for source in ("text", "qa", "abstracts", "code"):
            for r in read(f"work/{source}.jsonl.gz"):
                if r["split"] not in HOLDOUT:
                    continue
                key = r["case"]
                original = todo.pop(key)
                if not all(r[k] == original[k] for k in ("group", "split", "domain")):
                    raise ValueError("Generator request and comparison mismatch")
                item = {k: r[k] for k in ("domain", "case", "group", "split", "lang", "human", "ai", "model")}
                item["variants"] = {}
                info = {}
                for name in MODELS:
                    record = answers[name][key]
                    by_domain[r["domain"]][name + "_tasks"] += 1
                    if record["answer"]:
                        item["variants"][name] = record["answer"]
                    else:
                        by_domain[r["domain"]][name + "_empty"] += 1
                    if record["clipped"]:
                        by_domain[r["domain"]][name + "_clipped"] += 1
                    info[name] = {k: record[k] for k in ("tokens", "input_tokens", "clipped")}
                item["audit"] = info
                if source == "code":
                    item["status"] = {k: r["status"][k] for k in ("human", "ai")}
                else:
                    item["context"] = r["context"]
                yield item

    write(PRIVATE, joined())
    if todo:
        raise ValueError("Unmatched originals")
    save_json(
        RESULTS / "challenge-inputs.json",
        dict(
            totals={d: dict(c) for d, c in by_domain.items()},
            digest=sha256(PRIVATE),
            models={m: FILES[m]["sha256"] for m in MODELS},
            outputs={m: sha256(OUTPUT / f"{m}.jsonl") for m in MODELS},
        ),
    )


def texts(threads):
    sets = defaultdict(list)
    inputs = {}
    for r in read(PRIVATE):
        if r["domain"] == "python":
            continue
        sets[r["domain"], r["lang"], r["split"]].append(r)
        for k, t in semantic.keys(r, MODELS):
            inputs[uid(t)] = t
    vectors = semantic.encode(inputs, "cpu", threads)
    write(TEXT_CHECKS, (r for group in sets.values() for r in semantic.assess(group, vectors, MODELS)))


def code():
    from .wasi_checks import runner

    tasks = {r["case"]: r for r in read(programs.JOBS) if r["split"] in HOLDOUT}
    with runner() as run:

        def outcomes():
            for i, r in enumerate(q for q in read(PRIVATE) if q["domain"] == "python"):
                task = tasks.pop(r["case"])
                checked = {
                    m: programs.check_solution(task, answer, run) for m, answer in r["variants"].items()
                }
                if i % 50 == 0:
                    print("checks", i, flush=True)
                yield dict(
                    case=r["case"], status={**r["status"], **{m: checked.get(m, "empty") for m in MODELS}}
                )

        write(CODE_CHECKS, outcomes())
    if tasks:
        raise ValueError("Missing code trials")


def values(r):
    return {"human": r["human"], "ai": r["ai"], **r["variants"]}


def eligible_windows(r):
    """Discard windows copied from the common input before measuring recurrence."""
    k = 6 if r["lang"] == "zh" else 4
    common = set(quality.gram_ids(r["context"], k))
    return {name: [g for g in quality.gram_ids(t, k) if g not in common] for name, t in values(r).items()}


def phrase_scores(rows):
    refs = defaultdict(set)
    held = {}

    def part(r):
        return r["lang"], r["split"]

    for r in rows:
        if r["domain"] == "python" or set(r["variants"]) != set(MODELS):
            continue
        seqs = eligible_windows(r)
        size = min(map(len, seqs.values()))
        if not size:
            continue
        if int(uid("challenge-bank", r["group"]), 16) % 2:
            held[r["case"]] = part(r), seqs
        else:
            for name, v in seqs.items():
                ref = refs[part(r), name]
                ref.update(rng("chall-phrase", r["case"], name).sample(v, size))
    result = {}
    for key, (group, seqs) in held.items():
        if all(refs[group, m] for m in SIDES):
            result[key] = {m: round(sum(g in refs[group, m] for g in v) / len(v), 7) for m, v in seqs.items()}
    return result


def equal(r):
    vals = values(r)
    if r["domain"] == "python" or set(vals) != set(SIDES):
        return {}
    n = min(48, *(len(writing.TOKEN.findall(v)) for v in vals.values()))
    if n < 3:
        return {}
    return {name: writing.prefix(t, n) for name, t in vals.items()}


def export():
    meta = load_json(RESULTS / "challenge-inputs.json")
    if meta["digest"] != sha256(PRIVATE):
        raise ValueError("Stale private records")
    sem = {r["case"]: r["results"] for r in read(TEXT_CHECKS)}
    code = {r["case"]: r["status"] for r in read(CODE_CHECKS)}
    by_domain = defaultdict(list)
    for v in read(PRIVATE):
        by_domain[v["domain"]].append(v)
    results = {}
    for d in DOMAINS:
        rows = by_domain.pop(d)
        phrases = phrase_scores(rows)
        cols = schema(d)["columns"]
        extract = programs.features if d == "python" else writing.features
        originals = {r["case"]: r for r in matrix(d, HOLDOUT)}

        def measured():
            for r in sorted(rows, key=lambda v: v["case"]):
                key = r["case"]
                anchor = originals.pop(key)
                base = {k: r[k] for k in ("case", "split", "group", "lang", "audit", "model")}
                if any(base[k] != anchor[k] for k in ("split", "group", "lang", "model")):
                    raise ValueError("Wrong held-out group")
                input_set = values(r)
                x = {name: extract(t) for name, t in input_set.items()}
                nums = {name: vector(cols, entry) for name, entry in x.items()}
                if [nums["human"], nums["ai"]] != anchor["x"]:
                    raise ValueError("Human or primary measurements changed")
                if d == "python":
                    base["status"] = code.pop(key)
                    pair_input = dict(**{k: v for k, v in r.items() if k != "status"}, status=base["status"])
                    outcome = None
                else:
                    base["scripts"] = {name: observed_language(t) for name, t in input_set.items()}
                    pair_input = {**r, **input_set}
                    outcome = sem.pop(key)
                checks = {}
                for name in MODELS:
                    if name in x:
                        checks[name] = quality.check_pair(
                            pair_input, [x["human"], x[name]], {} if outcome else None, outcome, other=name
                        )
                        if d != "python":
                            runs = [
                                quality.gram_ids(input_set[k], 6 if r["lang"] == "zh" else 4)
                                for k in ("human", name)
                            ]
                            if all(runs):
                                checks[name]["recurrence"] = [
                                    round(1 - len(set(seq)) / len(seq), 7) for seq in runs
                                ]
                if d == "python":
                    for m in MODELS:
                        checks.setdefault(m, {})["failed"] = [
                            int(base["status"][k] != "pass") for k in ("human", m)
                        ]
                if key in phrases:
                    base["repeated"] = phrases[key]
                if trimmed := equal(r):
                    base["equal"] = {m: vector(cols, extract(t)) for m, t in trimmed.items()}
                base.update(x={m: v for m, v in nums.items() if m in MODELS}, checks=checks)
                yield base

        dest = ROOT / f"{d}.jsonl.gz"
        write(dest, measured())
        if originals:
            raise ValueError("Incomplete comparison data")
        results[d] = dict(
            pairs=len(rows),
            novel_phrases=len(phrases),
            sha256=sha256(dest),
            measurement_sha256=schema(d)["sha256"],
        )
        print(d, len(rows), len(phrases), flush=True)
    if code or sem or by_domain:
        raise ValueError("Unmatched generator results")
    save_json(ROOT / "index.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["merge", "code", "texts", "export"])
    p.add_argument("--threads", type=int, default=6)
    opt = p.parse_args()
    if opt.stage == "texts":
        texts(opt.threads)
    else:
        {"merge": merge, "code": code, "export": export}[opt.stage]()
