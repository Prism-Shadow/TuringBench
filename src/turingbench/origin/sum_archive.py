"""Bind the historical SVAMP and GSM8K registers and public-equation tasks to the original blobs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .catalog import DATA, sha256
from .common import RAW, read, uid, write
from .sum_checks import DEC, equation, literal, parse_output

DIR = DATA / "arithmetic"
ORIGINAL = DIR / "history.jsonl.gz"
PREDICTED = DIR / "answers.jsonl.gz"
GENERATIONS = Path("work") / "arithmetic" / "generations"
SETS = {"svamp": 1000, "gsm": 1319}
VARIANTS = ("direct", "listed")
BLOBS = {
    "svamp/SVAMP.json": "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
    "svamp/LICENSE": "07ce3a34de7a865345634f9278bc26ddcacc2d0defd348c28e3f4603448b9ba4",
    "gsm/test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "gsm/LICENSE": "86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b",
}


def canonical(body):
    return " ".join(re.sub(DEC, "#", body.lower()).split())


def quantities(question):
    return [n.replace(",", "") for n in re.findall(DEC, question)]


def original():
    base = RAW / "arithmetic"
    if any(sha256(base / n) != digest for n, digest in BLOBS.items()):
        raise ValueError("The original 2021 files or permissions changed")
    svamp = json.loads((base / "svamp/SVAMP.json").read_text(encoding="utf8"))
    gsm = list(read(base / "gsm/test.jsonl"))
    if (len(svamp), len(gsm)) != (1000, 1319):
        raise ValueError("Changed number of problems")
    for j, r in enumerate(svamp, 1):
        if r["ID"] != f"chal-{j}" or not r["Answer"].is_integer():
            raise ValueError("Original SVAMP ids or target format changed")
        text = r["Body"].strip() + " " + r["Question"].strip()
        group = uid("arithmetic", "svamp", "body", canonical(r["Body"]))
        ask = uid("arithmetic", "svamp", "question", canonical(r["Question"]))
        target = str(int(r["Answer"]))
        yield (
            text,
            dict(
                source="svamp",
                index=j,
                case=uid("arithmetic", "svamp", j),
                group=group,
                ask=ask,
                digits=quantities(text),
                final=target,
                equations=[r["Equation"].strip() + "=" + target],
                unreadable=0,
                year=2021,
            ),
        )
    for j, r in enumerate(gsm, 1):
        a, final = r["answer"].split("####")
        expr = re.findall(r"<<([^<>]+)>>", a)
        if not len(expr) == a.count("<<") == a.count(">>"):
            raise ValueError("Missing a tagged calculation")
        target = final.strip().replace(",", "")
        if not re.fullmatch(r"-?[0-9]+", target):
            raise ValueError("Non-integer historical result")
        k = uid("arithmetic", "gsm", j)
        yield (
            r["question"].strip(),
            dict(
                source="gsm",
                index=j,
                case=k,
                group=k,
                final=target,
                equations=expr,
                unreadable=0,
                year=2021,
            ),
        )


def task(question, row, mode):
    if mode == "direct":
        start = "Give only the final numerical answer, as an integer with no units or explanation."
        n = 24
    elif mode == "listed":
        cardinal = (
            "exactly one arithmetic equation using only the numbers from the problem"
            if row["source"] == "svamp"
            else "the arithmetic equations for the answer, one per line"
        )
        start = (
            "Give " + cardinal + ". Each line must be a numerical expression followed by = and its value. "
            "Use only digits, decimal points, parentheses and + - * / in expressions. "
            "End with a separate line FINAL: followed by the final integer. No prose, labels on equations, "
            "units or code."
        )
        n = 80 if row["source"] == "svamp" else 240
    else:
        raise ValueError("Unknown condition")
    return dict(
        task="arithmetic",
        domain=row["source"] + "-" + mode,
        case=uid("arithmetic-task", row["case"], mode),
        sample_seed=row["case"],
        instruction=start + "\n\n" + question,
        max_tokens=n,
    )


def prepare():
    rows = [row for _, row in original()]
    if len({r["case"] for r in rows}) != sum(SETS.values()):
        raise ValueError("Arithmetic input count")
    for r in rows:
        for e in r["equations"]:
            equation(e)
        literal(r["final"])
    write(ORIGINAL, rows)
    DIR.mkdir(parents=True, exist_ok=True)
    for d in SETS:
        text = (RAW / "arithmetic" / d / "LICENSE").read_text(encoding="utf-8")
        (DIR / (d + "-LICENSE.txt")).write_text(text, encoding="utf-8", newline="\n")
    print(
        "2021 references", len(rows), "total equalities", sum(len(r["equations"]) for r in rows), flush=True
    )


def jobs():
    seen = set()
    for (q, r), prev in zip(original(), read(ORIGINAL), strict=True):
        if r != prev:
            raise ValueError("Historical material mismatch")
        for k in VARIANTS:
            msg = task(q, r, k)
            if msg["case"] in seen:
                raise ValueError("Repeated request for arithmetic example")
            seen.add(msg["case"])
            yield msg


def package():
    from .challenge_generate import MODELS, read_existing

    todo = {r["case"]: r for r in jobs()}
    if len(todo) != 2 * sum(SETS.values()):
        raise ValueError("Incomplete input")
    variants = {m: read_existing(m, todo, GENERATIONS) for m in MODELS}
    if any(set(records) != set(todo) for records in variants.values()):
        raise ValueError("Missing model responses")
    out = []
    for item in read(ORIGINAL):
        record = {"case": item["case"], "models": {}}
        for model, pool in variants.items():
            result = {}
            for k in VARIANTS:
                source = pool[uid("arithmetic-task", item["case"], k)]
                result[k] = dict(
                    **parse_output(source["answer"]),
                    clipped=source["clipped"],
                    tokens=source["tokens"],
                    request=source["request"],
                )
            record["models"][model] = result
        out.append(record)
    write(PREDICTED, out)
    print("Complete", len(out), len(todo) * len(variants), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "package"))
    if cli.parse_args().stage == "prepare":
        prepare()
    else:
        package()
