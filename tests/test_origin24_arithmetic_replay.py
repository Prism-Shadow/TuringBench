"""Recheck archived decimals and every public numeric answer without the study's expression parser."""

import ast
import gzip
import json
import operator
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "research" / "origin24"
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Div: operator.truediv, ast.Mult: operator.mul}


def data(name):
    with gzip.open(BASE / "data/arithmetic" / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def totals(name):
    return json.loads((BASE / "results/arithmetic" / (name + ".json")).read_text(encoding="utf8"))


def number(s):
    return Fraction(s.replace(",", "")) if s is not None else None


def left_value(s):
    # Replace decimal atoms with indexed exact rationals before parsing. Neither source
    # nor syntax trees are executed. Visit only sign, parenthesis and arithmetic nodes.
    assert 0 < len(s) <= 260 and re.fullmatch(r"[\s0-9.,*/()+-]+", s)
    atoms = {}

    def insert(match):
        name = "v" + str(len(atoms))
        atoms[name] = number(match.group())
        return name

    text = re.sub(r"[\d,]+(?:\.\d+)?|\.\d+", insert, s)

    def visit(node):
        if isinstance(node, ast.Name):
            return atoms[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](visit(node.left), visit(node.right))
        raise AssertionError("Unexpected arithmetic term")

    return visit(ast.parse(text, mode="eval").body)


def audit(row, *, single):
    eqs = row["equations"]
    out = Counter(marked=len(eqs), unequal=0, undefined=0, near=0)
    last = None
    for text in eqs:
        left, right = text.split("=")
        last = number(right.strip())
        try:
            delta = abs(left_value(left.strip()) - last)
        except ZeroDivisionError:
            out["undefined"] += 1
            continue
        out["unequal"] += int(delta > 0)
        out["near"] += int(0 < delta <= Fraction(1, 100))
    out["sound"] = int(
        bool(eqs)
        and not row["unreadable"]
        and (not single or len(eqs) == 1)
        and not out["unequal"]
        and not out["undefined"]
    )
    out["last_match"] = int(last is not None and number(row["final"]) == last)
    return out


def test_reference_equations_replay():
    checked = defaultdict(Counter)
    for row in data("history"):
        checked[row["source"]].update(audit(row, single=False))
    expected = totals("history")
    assert len(checked) == 2 and sum(v["marked"] for v in checked.values()) == 5282
    for name, stats in checked.items():
        for k, value in stats.items():
            assert value == expected[name]["counts"][k]


def test_explicit_finals_coherence_and_paired_differences():
    keys = {r["case"]: (r["source"], number(r["final"])) for r in data("history")}
    assert len(keys) == 2319
    counters = defaultdict(Counter)
    for item in data("answers"):
        source, target = keys.pop(item["case"])
        assert set(item["models"]) == {"glm9", "qwen9", "ministral14"}
        for m, pair in item["models"].items():
            q = pair["listed"]
            a = number(pair["direct"]["final"]) == target
            b = number(q["final"]) == target
            counts = audit(q, single=source == "svamp")
            complete = bool(counts["sound"] and counts["last_match"])
            counts.update(
                direct_correct=int(a),
                correct=int(b),
                both_correct=int(a and b),
                listed_only=int(b and not a),
                direct_only=int(a and not b),
                neither=int(not (a or b)),
                verified=int(complete and b),
                coherent_wrong=int(complete and not b),
                correct_with_error=int(b and counts["unequal"] + counts["undefined"] > 0),
            )
            counters[source, m].update(counts)
    assert not keys
    expected = totals("results")["records"]
    for (source, model), summary in counters.items():
        for k, v in summary.items():
            assert v == expected[source]["arms"][model]["counts"][k], (source, model, k)
