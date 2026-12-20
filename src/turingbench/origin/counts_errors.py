"""Diagnostic codes for free Chinese evidence. Never save the uncontrolled string."""

from __future__ import annotations

import math
import re
from collections import Counter

from . import counts as c

MODES = ("match", "other", "opposite", "omitted", "unknown", "copy", "format")
ISSUES = ("name", "value", "model_count", "human_count", "notation")
FIELDS = (*MODES, *ISSUES)
PATTERN = re.compile(
    r"([A-Z]) (.+)为 ([^。\n]+)。仅模型稿落入该档的有 ([^ \n]+) 对，仅人类稿落入的有 ([^ \n]+) 对。"
)


def test_number(a, b):
    try:
        return math.isfinite(float(a)) and float(a) == float(b)
    except (ValueError, OverflowError):
        return False


def compare(text, gold, side, available):
    if text == gold:
        return ["match"]
    if text == c.EMPTY:
        return ["omitted"]
    match = PATTERN.fullmatch(text)
    if not match:
        return ["format"]
    letter, name, value, ai, human = match.groups()
    if letter not in available:
        return ["unknown"]
    title, x, m, h = available[letter]
    issues = ["name"] if title != name else []
    changed = False
    for k, actual, expected in (("value", value, x), ("model_count", ai, m), ("human_count", human, h)):
        if actual != expected:
            if test_number(actual, expected):
                changed = True
            else:
                issues.append(k)
    if changed:
        issues.append("notation")
    if issues:
        return ["copy", *issues]
    return ["other" if (int(m) > int(h)) == (side == "模型") else "opposite"]


def diagnose(prompt, expected, actual):
    available = {}
    for line in prompt.splitlines():
        v = line.split(" | ")
        if len(v) == 5 and v[0][:1] in c.LETTERS and v[0][1:2] == " " and v[2].isdigit() and v[3].isdigit():
            available[v[0][0]] = (v[0][2:], *v[1:4])
    lines = actual.split("\n")
    gold = expected.split("\n")
    result = {}
    for i, (tag, title) in enumerate(zip(c.DIRECTIONS, ("模型", "人类"), strict=True)):
        prefix = "偏向" + title + "　"
        if i >= len(lines) or not lines[i].startswith(prefix):
            result[tag] = ["format"]
        else:
            result[tag] = compare(lines[i][len(prefix) :], gold[i][len(prefix) :], title, available)
    return result


def valid(obj):
    return (
        isinstance(obj, dict)
        and set(obj) == set(c.DIRECTIONS)
        and all(
            isinstance(line, list)
            and len(line) > 0
            and line[0] in MODES
            and (len(line) > 1) == (line[0] == "copy")
            and not set(line[1:]) - set(ISSUES)
            and len(set(line)) == len(line)
            for line in obj.values()
        )
    )


def totals(records):
    bins = Counter()
    for r in records:
        if not valid(r):
            raise ValueError("Invalid free evidence classification")
        for side, line in r.items():
            bins.update(f"{side}_{k}" for k in line)
    return {f"{s}_{k}": bins[f"{s}_{k}"] for s in c.DIRECTIONS for k in FIELDS}
