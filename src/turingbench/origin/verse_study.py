"""Same opening, identical rhyme lookup. Keep format failures and literal matches visible."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import mean

from . import verse_archive as a
from .catalog import RESULTS, load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, split_for, uid

OUT = RESULTS / "verse"
DRAWS = 4000
FIXED = ("historical", *MODELS)


def source():
    rows = list(read(a.HISTORY))
    info = load_json(a.INDEX)
    table = load_json(a.TABLE)
    keys = a.letters(table)
    tally = info["counts"]
    if (
        info["version"] != a.ORIGIN
        or info["sha256"] != a.POEMS
        or info["rhyme"] != a.RHYMES
        or len(table) != 30
        or tally["selected"] != len(rows)
        or len({r["case"] for r in rows}) != len(rows)
        or sum(r["target"] is not None for r in rows) != tally["hint"]
        or Counter(r["split"] for r in rows) != tally["by_split"]
    ):
        raise ValueError("Stale historical subset")
    available = set()
    groups = Counter()
    for r in rows:
        text = r["lines"]
        groups[r["group"]] += 1
        if (
            len(text) != 4
            or not all(a.NORMAL_LINE.fullmatch(v) for v in text)
            or available.intersection(text)
            or r["year"] != 2021
            or r["case"] != uid("verse", "id", r["entry"])
            or split_for(r["group"]) != r["split"]
            or (r["target"], r["options"]) != a.target(table, keys, text[0])
        ):
            raise ValueError("Inconsistent group, opening, form or hint")
        available.update(text)
    if len(groups) != tally["groups"] or max(groups.values()) > a.CAP:
        raise ValueError("Changed author cap")
    return rows, keys, a.letters(table, "body")


def valid_metadata(item):
    """Keep the interrupted request as a failed answer with unknown usage."""
    if type(item["non_answer"]) is not bool:
        return False
    if item["non_answer"] and (
        item["segments"] or item["lines"] or item["characters"] or item["nonhan"] or item["echo"]
    ):
        return False
    if item["tokens"] is None:
        return (
            item["request"] == "ac0c06fb876decf1585736a7" and item["non_answer"] and item["clipped"] is None
        )
    return type(item["tokens"]) is int and 0 <= item["tokens"] <= 88 and type(item["clipped"]) is bool


def answers(rows):
    from .challenge_generate import fingerprint

    content = list(read(a.ANSWERS))
    for r, rec in zip(rows, content, strict=True):
        if rec["case"] != r["case"] or set(rec["models"]) != set(MODELS):
            raise ValueError("Missing verse generation")
        for m, g in rec["models"].items():
            if set(g) != set(a.modes(r)):
                raise ValueError("Unexpected optional hint")
            for mode, item in g.items():
                text = item["lines"]
                if (
                    item["request"] != fingerprint(a.task(r, mode), m)
                    or not valid_metadata(item)
                    or len(text) not in (0, 3)
                    or sum(item["segments"]) != item["characters"] + item["nonhan"]
                    or (item["characters"] == 21 and not item["nonhan"]) != bool(text)
                    or bool(text and not item["echo"]) != item["loose"]
                    or (item["loose"] and item["segments"] == [7] * 3) != item["strict"]
                    or any(not a.NORMAL_LINE.fullmatch(s) for s in text)
                    or (r["lines"][0] in text and not item["echo"])
                ):
                    raise ValueError("Unverified verse generation or format count")
        r["models"] = rec["models"]


def poem(row, name):
    if name == "historical":
        return dict(lines=row["lines"][1:], strict=True, loose=True, echo=False, clipped=False)
    m, _, mode = name.partition("/")
    return row["models"][m][mode or "plain"]


def rhyme(second, last, target, lookup):
    i, j = second[-1], last[-1]
    left, right = lookup.get(i, ()), lookup.get(j, ())
    shared = sorted(set(left).intersection(right))
    allowed = bool(shared) and (not target or target in shared)
    return dict(
        same=i == j,
        unchecked=not (left and right),
        multiple=len(left) > 1 or len(right) > 1,
        shared=bool(shared),
        any_different=i != j and bool(shared),
        passed=i != j and allowed,
        unique=i != j and allowed and len(left) == len(right) == 1,
    )


def mark(r, p, keys, body):
    features = dict(strict=p["strict"], loose=p["loose"], echo=p["echo"], clipped=p["clipped"])
    v = p["lines"]
    if p["loose"]:
        e = rhyme(v[0], v[-1], r["target"], keys)
        features["loose_passed"] = e["passed"]
        if p["strict"]:
            features.update(**e)
            features["body_passed"] = rhyme(v[0], v[-1], r["target"], body)["passed"]
            features["changed"] = e["passed"] != features["body_passed"]
            choices = r["options"]
            features["both_listed"] = v[0][-1] in choices and v[2][-1] in choices
            features["one_listed"] = v[0][-1] in choices or v[2][-1] in choices
            features["all_equal"] = v == r["lines"][1:]
            features["any_equal"] = bool(set(v).intersection(r["lines"][1:]))
            features["repeated"] = len(set(v)) < len(v)
    return features


FIELDS = (
    "strict",
    "loose",
    "echo",
    "clipped",
    "same",
    "unchecked",
    "multiple",
    "shared",
    "any_different",
    "passed",
    "unique",
    "body_passed",
    "changed",
    "both_listed",
    "one_listed",
    "all_equal",
    "any_equal",
    "repeated",
    "loose_passed",
)


def totals(entries):
    return dict(n=len(entries), **{f: sum(bool(x.get(f)) for x in entries) for f in FIELDS})


def windows(lines):
    if len(lines) != 3 or any(len(line) != 7 for line in lines):
        raise ValueError("Need three lines of seven")
    return [line[i : i + 5] for line in lines for i in range(3)]


def reuse(rows, name):
    indexed = defaultdict(set)
    all_items = []
    for row in rows:
        x = poem(row, name)
        if not x["strict"]:
            raise ValueError("Invalid phrase denominator")
        grams = windows(x["lines"])
        all_items.append((row["group"], grams))
        for word in set(grams):
            indexed[word].add(row["group"])
    counts = [sum(len(indexed[q]) > 1 for q in units) for group, units in all_items]
    return dict(
        distinct=len(indexed),
        multiple_groups=sum(len(z) > 1 for z in indexed.values()),
        starts=9 * len(rows),
        shared=sum(counts),
        any=sum(n > 0 for n in counts),
        rate=sum(counts) / (len(rows) * 9) if rows else None,
    )


def matched(rows, names, marks):
    cases = [r for r in rows if all(marks[r["case"]][s]["strict"] for s in names)]
    clean = [
        r for r in cases if not any(marks[r["case"]][s]["any_equal"] for s in names if s != "historical")
    ]

    def view(items):
        return dict(
            n=len(items),
            groups=len({r["group"] for r in items}),
            sources={
                name: dict(**totals([marks[r["case"]][name] for r in items]), reuse=reuse(items, name))
                for name in names
            },
        )

    return dict(common=view(cases), no_line_match=view(clean))


def compare(rows, name, baseline, marks, groups, weights):
    import numpy as np

    rates = defaultdict(list)
    tab = Counter()
    for r in rows:
        row = marks[r["case"]]
        x, y = (int(row[k].get("passed", False)) for k in [baseline, name])
        tab[str(x) + str(y)] += 1
        rates[r["group"]].append(y - x)
    if not rates:
        raise ValueError("Empty verse contrast")
    n = np.array([len(rates.get(g, ())) for g in groups], float)
    z = np.array([sum(rates.get(g, ())) for g in groups], float)
    boot = (weights @ z) / (weights @ n)
    low = 0.025 / (2 * len(MODELS))
    return dict(
        n=len(rows),
        groups=len(rates),
        first=baseline,
        second=name,
        joint={a: tab[a] for a in ("00", "01", "10", "11")},
        change=float(z.sum() / n.sum()),
        equal_authors=mean(mean(v) for v in rates.values()),
        interval=np.quantile(boot, [low, 1 - low]).tolist(),
    )


def study(include=False):
    rows, keys, body = source()
    setup = ["historical"]
    if include:
        answers(rows)
        setup += list(MODELS) + [m + "/hint" for m in MODELS]
    named = [r for r in rows if r["target"]]
    free = [r for r in rows if not r["target"]]
    marks = {
        r["case"]: {
            name: mark(r, poem(r, name), keys, body) for name in setup if r["target"] or "/" not in name
        }
        for r in rows
    }
    panels = {}
    for key, subset in [("all", rows), ("named", named), ("free", free)]:
        panels[key] = dict(
            n=len(subset),
            groups=len({r["group"] for r in subset}),
            sources={
                s: totals([marks[r["case"]][s] for r in subset])
                for s in setup
                if key == "named" or "/" not in s
            },
        )
    result = dict(
        history=sha256(a.HISTORY),
        table=sha256(a.TABLE),
        level_chars=len(keys),
        unambiguous=sum(len(v) == 1 for v in keys.values()),
        panels=panels,
    )
    if not include:
        result["reuse"] = reuse(rows, "historical")
        return result
    from .metrics import rand

    groups = sorted({r["group"] for r in rows})
    weights = rand("verse", "common").exponential(size=(DRAWS, len(groups)))
    differences = {}
    for m in MODELS:
        differences[m] = compare(rows, m, "historical", marks, groups, weights)
        differences[m + "/hint"] = compare(named, m + "/hint", m, marks, groups, weights)
    result.update(
        draws=DRAWS,
        comparisons=len(differences),
        differences=differences,
        answers=sha256(a.ANSWERS),
        matched=matched(rows, FIXED, marks),
        named_matched=matched(named, setup, marks),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("history", "results"))
    opts = p.parse_args()
    result = study(opts.stage == "results")
    save_json(OUT / (opts.stage + ".json"), result)
    for label, part in result["panels"].items():
        for name, r in part["sources"].items():
            print(label, name, r["n"], r["strict"], r["passed"], r["unique"], r["all_equal"], flush=True)
