"""Independent program checks with literal EvalPlus inputs, in CPython-WASI only."""

from __future__ import annotations

import argparse
import ast
import json
import math
from collections import Counter

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

ROOT = RAW / "plus"
TABLE = DATA / "extra-tests.jsonl.gz"
SUMMARY = RESULTS / "extra-tests.json"
SOURCES = ("human", "ai", "glm9", "ministral14", "qwen9")
SETS = {"test": "MbppPlus", "external": "HumanEvalPlus"}
DIGESTS = {
    "MbppPlus.jsonl.gz": "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    "MbppPlus-OriginFmt.jsonl.gz": "7a5aec547b134fa297ee6c45f829298aa3f58de02547b8d8a5c3d85d9cb10efc",
    "HumanEvalPlus.jsonl.gz": "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    "HumanEvalPlus-OriginFmt.jsonl.gz": "daa7661c8189924068069b0872a440b491edb60f8bdf431d5957adc88d18bae5",
}
# Exclude tasks for which upstream requires a different notion of equality.
EXCEPTIONS = {
    "test": {
        "are_equivalent",
        "sum_div",
        "surface_Area",
        "digit_distance_nums",
        "check_str",
        "text_match_three",
        "text_starta_endb",
        "similar_elements",
        "find_char_long",
        "common_in_nested_lists",
        "extract_singly",
        "larg_nnum",
        "intersection_array",
        "find_dissimilar",
        "Diff",
    },
    "external": {"find_zero"},
}
MINIMUM = 10
LIMIT = 96
MAX_PAIR = 4000
MAX_BATCH = 32000


def released(stem):
    name = stem + ".jsonl.gz"
    path = ROOT / name
    if sha256(path) != DIGESTS[name]:
        raise ValueError("Unexpected independent tests")
    records = {}
    for r in read(path):
        num = int(str(r["task_id"]).split("/")[-1])
        if num in records:
            raise ValueError("Duplicate test ID")
        records[num] = r
    return records


def literals(text):
    """Ignore imports and test code in the file, keeping unambiguous literal assignments only."""
    out = {}
    for node in ast.walk(ast.parse(text)):
        if not (
            isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        ):
            continue
        k = node.targets[0].id
        if k not in ("inputs", "results"):
            continue
        value = ast.literal_eval(node.value)
        if k in out or type(value) is not list:
            raise ValueError("Ambiguous inputs")
        out[k] = value
    if set(out) != {"inputs", "results"} or len(out["inputs"]) != len(out["results"]):
        raise ValueError("Not paired literals")
    return zip(out["inputs"], out["results"], strict=True)


def json_key(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def simple(value):
    """Only finite plain scalars, dictionaries, tuples and lists have stable portable reprs."""
    if type(value) in (list, tuple):
        return all(simple(x) for x in value)
    if type(value) is dict:
        return all(simple(k) and simple(x) for k, x in value.items())
    if type(value) is float:
        return math.isfinite(value)
    return type(value) in (str, int, bool, type(None))


def choose(task, master, formatted):
    number = int(str(task["locator"]).split("/")[-1])
    case = task["case"]
    rec = master.get(number)
    if not rec or number not in formatted:
        return "unavailable", [], None
    entry = rec["entry_point"]
    if entry != task["entry"] or formatted[number].get("entry_point", entry) != entry:
        return "interface", [], None
    if entry in EXCEPTIONS[task["split"]]:
        return "special", [], None
    if not isinstance(rec["plus_input"], list):
        return "format", [], None
    try:
        available = {json_key(v) for v in rec["plus_input"]} - {json_key(v) for v in rec["base_input"]}
        examples = {}
        for i, (args, expected) in enumerate(literals(formatted[number]["test"])):
            if not isinstance(args, (list, tuple)) or not simple(args) or not simple(expected):
                continue
            key = json_key(args)
            if key not in available:
                continue
            if key in examples:
                if examples[key][2] != expected:
                    return "inconsistent", [], None
                continue
            if len(ascii((args, expected))) <= MAX_PAIR:
                examples[key] = (i, args, expected)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return "format", [], None
    selected = sorted(examples.values(), key=lambda row: (uid("plus-input-v1", case, row[0]), row[0]))[:LIMIT]
    if len(selected) < MINIMUM:
        return "few", [], None
    atol = float(rec["atol"])
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("Bad tolerance")
    return "eligible", selected, max(atol, 1e-6)


def batches(items):
    chunk = []
    size = 0
    for i, args, expected in items:
        size_i = len(ascii((args, expected))) + 2
        # The WASI diagnostic channel is bounded to 1024 bytes. Leave space for the summary prefix.
        if chunk and (size + size_i > MAX_BATCH or len(chunk) >= 512):
            yield chunk
            chunk = []
            size = 0
        chunk.append((i, args, expected))
        size += size_i
    if chunk:
        yield chunk


# The archived candidate and every additional invocation are evaluated exclusively by the WASI guest.
HARNESS = """
import math as _tb_math
def _tb_near(a,b):
    if a == b:
        return True
    if type(b) is float and type(a) in (int,float):
        return _tb_math.isclose(a,b,rel_tol=1e-5,abs_tol=_tb_tol)
    if type(b) in (tuple,list) and type(a) is type(b) and len(a) == len(b):
        return all(_tb_near(x,y) for x,y in zip(a,b))
    return False
def _tb_trial(inputs):
    sequence=[]
    for args,target in inputs:
        try:
            observed=_tb_call(*args)
            sequence.append("p" if _tb_near(observed,target) else "d")
        except Exception:
            sequence.append("e")
    print("TB_RESULT "+"".join(sequence))
"""


def check(run, source, entry, selected, tol):
    from .programs import guarded

    if not entry.isidentifier() or guarded(source):
        raise ValueError("Unexpected code in originally passing set")
    counts = Counter()
    problems = Counter()
    first = {}
    for chunk in batches(selected):
        examples = ascii([(args, y) for _, args, y in chunk])
        payload = source + "\n\n" + HARNESS + f"\n_tb_call={entry}\n_tb_tol={tol!r}\n_tb_trial({examples})\n"
        result = run(payload, debug=True)
        if isinstance(result, str):
            error = result
        else:
            status, out, _, _ = result
            last = out.splitlines()[-1] if out else b""
            valid = last.startswith(b"TB_RESULT ")
            codes = last[len(b"TB_RESULT ") :]
            if status == "pass" and valid and len(codes) == len(chunk) and set(codes) <= set(b"pde"):
                for (index, _, _), char in zip(chunk, codes.decode("ascii"), strict=True):
                    outcome = {"e": "exception", "d": "different", "p": "match"}[char]
                    counts[outcome] += 1
                    if outcome != "match":
                        first.setdefault(outcome, index)
                continue
            error = status if status != "pass" else "unreadable"
        problems[error] += len(chunk)
        counts["unresolved"] += len(chunk)
    final = "conflict" if first else "unknown" if problems else "pass"
    return dict(counts=dict(counts), errors=dict(problems), first=first, final=final)


def evaluate():
    from . import challenge_pack, programs, wasi_checks

    if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
        raise ValueError("Changed programs")
    tasks = {r["case"]: r for r in read(programs.JOBS) if r["split"] in SETS}
    original = {r["case"]: r["status"] for r in read(challenge_pack.CODE_CHECKS)}
    samples = {r["case"]: r for r in read(challenge_pack.PRIVATE) if r["domain"] == "python"}
    if set(original) != set(samples) or not set(samples) <= set(tasks):
        raise ValueError("Incomplete test agreement")
    pairs = {k: (released(v), released(v + "-OriginFmt")) for k, v in SETS.items()}
    records = []
    eligible = Counter()
    with wasi_checks.runner() as run:
        for i, c in enumerate(sorted(samples)):
            task = tasks[c]
            item = samples[c]
            if any(item[k] != task[k] for k in ("group", "human", "split")) or set(original[c]) != set(
                SOURCES
            ):
                raise ValueError("Unmatched historical implementation")
            split = task["split"]
            reason, pool, tol = choose(task, *pairs[split])
            programs_by_source = challenge_pack.values(item)
            row = dict(
                case=c,
                group=task["group"],
                task=task["locator"],
                split=split,
                original=original[c],
                eligibility=reason,
                indices=[a[0] for a in pool],
                extra={},
            )
            eligible[split, reason] += 1
            if pool:
                for m in SOURCES:
                    if original[c][m] == "pass":
                        row["extra"][m] = check(run, programs_by_source[m], task["entry"], pool, tol)
            records.append(row)
            if i % 20 == 0:
                print("checked", i, len(samples), flush=True)
    write(TABLE, records)
    print(eligible, flush=True)


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    r = z**2 / n
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n * n))
    return [max(0.0, (p + r / 2 - half) / (1 + r)), min(1.0, (p + r / 2 + half) / (1 + r))]


def counts(rows, source):
    by_base = Counter(r["original"][source] for r in rows)
    observations = [r["extra"][source] for r in rows if source in r["extra"]]
    count = len(observations)
    failures = sum(r["final"] == "conflict" for r in observations)
    unknown = sum(r["final"] == "unknown" for r in observations)
    observed = Counter()
    missing = Counter()
    for item in observations:
        observed.update(item["counts"])
        missing.update(item["errors"])
    return dict(
        tasks=len(rows),
        base=dict(by_base),
        eligible=sum(r["eligibility"] == "eligible" for r in rows),
        retested=count,
        clean=count - failures - unknown,
        conflict=failures,
        unknown=unknown,
        different=sum("different" in r["first"] for r in observations),
        exception=sum("exception" in r["first"] for r in observations),
        bounds=[failures / count, (failures + unknown) / count] if count else None,
        interval=wilson(failures, count),
        calls=dict(observed),
        unresolved=dict(missing),
    )


def validate(row):
    positions = row["indices"]
    if set(row["original"]) != set(SOURCES) or row["split"] not in SETS:
        raise ValueError("Bad system coverage")
    if row["eligibility"] != "eligible":
        if row["extra"] or positions:
            raise ValueError("Tests outside selection")
        return
    if len(positions) != len(set(positions)) or not MINIMUM <= len(positions) <= LIMIT:
        raise ValueError("Wrong extra trial count")
    if set(row["extra"]) != {m for m in SOURCES if row["original"][m] == "pass"}:
        raise ValueError("Unexpected trial")
    for item in row["extra"].values():
        hist = item["counts"]
        if set(hist) - {"different", "exception", "unresolved", "match"} or any(n < 1 for n in hist.values()):
            raise ValueError("Invalid event")
        if sum(hist.values()) != len(positions) or sum(item["errors"].values()) != hist.get("unresolved", 0):
            raise ValueError("Dropped call")
        if set(item["first"]) != set(hist) & {"exception", "different"} or not set(
            item["first"].values()
        ) <= set(positions):
            raise ValueError("Missing counterexample")
        final = "conflict" if item["first"] else "unknown" if item["errors"] else "pass"
        if item["final"] != final:
            raise ValueError("Unexpected trial outcome")


def summary():
    from .catalog import matrix

    tasks = {r["case"]: r for r in matrix("python", list(SETS))}
    records = list(read(TABLE))
    groups = set()
    for r in records:
        validate(r)
        expected = tasks.pop(r["case"])
        if any(r[k] != expected[k] for k in ("split", "group")) or r["group"] in groups:
            raise ValueError("Wrong task group or partition")
        groups.add(r["group"])
    if tasks:
        raise ValueError("Missing original tasks")
    out = {}
    for split in SETS:
        rows = [r for r in records if r["split"] == split]
        variants = {
            "all": rows,
            "reference_agrees": [r for r in rows if r["extra"].get("human", {}).get("final") == "pass"],
            "shared_pass": [r for r in rows if len(r["extra"]) == len(SOURCES)],
        }
        out[split] = dict(
            eligibility=dict(Counter(r["eligibility"] for r in rows)),
            tests=sum(len(r["indices"]) for r in rows),
            populations={k: {m: counts(items, m) for m in SOURCES} for k, items in variants.items()},
        )
        print(split, len(rows), out[split]["eligibility"], out[split]["tests"])
    save_json(SUMMARY, dict(sources=DIGESTS, table=sha256(TABLE), partitions=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["evaluate", "summary"])
    (evaluate if parser.parse_args().step == "evaluate" else summary)()
