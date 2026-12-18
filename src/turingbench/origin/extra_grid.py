"""Post-hoc finite checks for two tasks with self-contained mathematical answers."""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict

from . import extra_tests as extra
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import read

FILE = DATA / "extra-grid.json"
SUMMARY = RESULTS / "extra-grid.json"
SUM = "HumanEval/40"
DIGIT = "HumanEval/97"


def cases():
    for size in (3, 4, 5):
        for xs in itertools.product(range(-3, 4), repeat=size):
            present = any(sum(triple) == 0 for triple in itertools.combinations(xs, 3))
            kind = "all_distinct" if len(set(xs)) == len(xs) else "repeated"
            yield SUM, kind + ("_present" if present else "_absent"), [list(xs)], present
    for x, y in itertools.product(range(-24, 25), repeat=2):
        expected = (abs(x) % 10) * (abs(y) % 10)
        label = "nonnegative" if min(x, y) >= 0 else "signed"
        if expected != (x % 10) * (y % 10):
            label += "_remainder_differs"
        yield DIGIT, label, [x, y], expected


def grids():
    result = defaultdict(lambda: defaultdict(list))
    for task, label, args, expect in cases():
        result[task][label].append((len(result[task][label]), args, expect))
    return result


def examples():
    return {SUM: [(0, [[1, 1, 1]], False)], DIGIT: [(0, [1, -16], 6)]}


def evaluate():
    from . import challenge_pack, programs, wasi_checks

    if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
        raise ValueError("Unexpected solutions")
    groups = grids()
    ids = {r["case"]: r for r in read(programs.JOBS) if r["locator"] in groups}
    original = {r["case"]: r["status"] for r in read(challenge_pack.CODE_CHECKS) if r["case"] in ids}
    out = {}
    with wasi_checks.runner() as run:
        for r in read(challenge_pack.PRIVATE):
            if r["case"] not in ids:
                continue
            info = ids[r["case"]]
            task = info["locator"]
            answers = challenge_pack.values(r)
            if set(answers) != set(extra.SOURCES) or set(original[r["case"]].values()) != {"pass"}:
                raise ValueError("Not all tasks previously passed")
            for m, code in answers.items():
                print(task, m, flush=True)
                measures = {}
                for k, records in {**groups[task], "example": examples()[task]}.items():
                    measures[k] = extra.check(run, code, info["entry"], records, 1e-6)
                out.setdefault(task, {})[m] = measures
    save_json(FILE, out)


def summary():
    table = load_json(FILE)
    grid = grids()
    if set(table) != set(grid):
        raise ValueError("Missing problem")
    results = {}
    for name, groups in grid.items():
        if set(table[name]) != set(extra.SOURCES):
            raise ValueError("Missing implementation")
        for m, rows in table[name].items():
            if set(rows) != {*groups, "example"}:
                raise ValueError("Missing result group")
            base = {}
            for tag, out in rows.items():
                items = groups[tag] if tag != "example" else examples()[name]
                c = out["counts"]
                if sum(c.values()) != len(items) or not (
                    set(c) <= {"match", "different", "unresolved", "exception"}
                ):
                    raise ValueError("Incorrect finite case totals")
                first = {k: items[index][1] for k, index in out["first"].items()}
                base[tag] = dict(n=len(items), counts=c, first=first)
            results.setdefault(name, {})[m] = base
        print(name, sum(map(len, groups.values())))
    save_json(SUMMARY, dict(source=sha256(FILE), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["evaluate", "summary"])
    (evaluate if parser.parse_args().step == "evaluate" else summary)()
