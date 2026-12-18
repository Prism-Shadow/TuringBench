"""Repeat first disagreements and resource-limited program checks one input per WASI guest."""

from __future__ import annotations

import argparse
from collections import Counter

from . import extra_tests as extra
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import read, write

OUT = DATA / "extra-single.jsonl.gz"
SUMMARY = RESULTS / "extra-single.json"


def attempt(run, code, entry, selected, tol):
    counts = Counter()
    problems = Counter()
    first = {}
    for item in selected:
        state = extra.check(run, code, entry, [item], tol)
        counts.update(state["counts"])
        problems.update(state["errors"])
        for error, pos in state["first"].items():
            first.setdefault(error, pos)
    final = "conflict" if first else "unknown" if problems else "pass"
    return dict(counts=dict(counts), errors=dict(problems), first=first, final=final)


def evaluate():
    from . import challenge_pack, programs, wasi_checks

    if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
        raise ValueError("Changed answers")
    tasks = {r["case"]: r for r in read(programs.JOBS)}
    materials = {r["case"]: r for r in read(challenge_pack.PRIVATE) if r["domain"] == "python"}
    pairs = {k: (extra.released(v), extra.released(v + "-OriginFmt")) for k, v in extra.SETS.items()}
    records = []
    with wasi_checks.runner() as run:
        for r in read(extra.TABLE):
            extra.validate(r)
            c = r["case"]
            affected = {m: d for m, d in r["extra"].items() if d["errors"] or d["first"]}
            if not affected:
                continue
            task = tasks[c]
            entry = task["entry"]
            code = challenge_pack.values(materials[c])
            _, pool, tol = extra.choose(task, *pairs[r["split"]])
            if r["indices"] != [p[0] for p in pool]:
                raise ValueError("Addition changed")
            lookup = {p[0]: p for p in pool}
            for m, d in affected.items():
                repeated = {}
                for kind, index in d["first"].items():
                    outcome = attempt(run, code[m], entry, [lookup[index]], tol)
                    repeated[kind] = next(iter(outcome["counts"]))
                row = dict(case=c, source=m, repeated=repeated)
                if d["errors"]:
                    row["fresh"] = attempt(run, code[m], entry, pool, tol)
                    print("retested", r["task"], m, len(pool), flush=True)
                records.append(row)
    write(OUT, records)


def summary():
    raw = list(read(extra.TABLE))
    if sha256(extra.TABLE) != load_json(extra.SUMMARY)["table"]:
        raise ValueError("Unexpected first-pass table")
    follow = {}
    for row in read(OUT):
        key = row["case"], row["source"]
        if key in follow:
            raise ValueError("Duplicate isolated run")
        follow[key] = row
    checks = {}
    for split in extra.SETS:
        subsets = [r for r in raw if r["split"] == split]
        tally = {}
        for m in extra.SOURCES:
            retested = Counter()
            repeated = Counter()
            calls = Counter()
            for r in subsets:
                obs = r["extra"].get(m)
                if not obs or not (obs["first"] or obs["errors"]):
                    continue
                check = follow.pop((r["case"], m))
                if set(check["repeated"]) != set(obs["first"]) or ("fresh" in check) != bool(obs["errors"]):
                    raise ValueError("Unmatched trial")
                for before, after in check["repeated"].items():
                    repeated[before + "-" + after] += 1
                if obs["errors"]:
                    extra.validate(dict(r, extra={**r["extra"], m: check["fresh"]}))
                    retested[obs["final"] + "-" + check["fresh"]["final"]] += 1
                    calls.update(check["fresh"]["counts"])
            tally[m] = dict(repeated=dict(repeated), transitions=dict(retested), isolated=dict(calls))
        checks[split] = tally
    if follow:
        raise ValueError("Unmatched isolated run")
    save_json(SUMMARY, dict(partitions=checks, primary=sha256(extra.TABLE), follow=sha256(OUT)))
    print("Isolated rechecks finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["evaluate", "summary"])
    (evaluate if parser.parse_args().step == "evaluate" else summary)()
