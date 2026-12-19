"""Reconcile the public equations, matched answers, format losses and symbolic identities."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import fmean

from .catalog import RESULTS, save_json
from .challenge_files import MODELS
from .common import read
from .sum_archive import ORIGINAL, PREDICTED, SETS, VARIANTS
from .sum_checks import (
    binary,
    calculate,
    check,
    equation,
    equivalent,
    literal,
    operands,
)

DRAWS = 4000
HOME = RESULTS / "arithmetic"
SV = "svamp"
GSM = "gsm"


def collect(rows):
    stats = Counter()
    for row in rows:
        stats.update(row)
    return dict(stats)


def reconcile():
    expected = [(src, j) for src, n in SETS.items() for j in range(1, n + 1)]
    records = list(read(ORIGINAL))
    if [(r["source"], r["index"]) for r in records] != expected or (
        len({r["case"] for r in records}) != len(expected) or any(r["year"] != 2021 for r in records)
    ):
        raise ValueError("Missing historical arithmetic problems")
    out = defaultdict(list)
    for r in records:
        out[r["source"]].append(r)
    return out


def alternates(rows):
    per_group = defaultdict(set)
    for r in rows:
        per_group[r["group"]].add(r["ask"])
    return {k for k, v in per_group.items() if len(v) > 1}


def selection(r):
    digits = [literal(n) for n in r["digits"]]
    original, rhs = equation(r["equations"][0])
    if not binary(original):
        return "constant"
    if len(set(digits)) != len(digits):
        return "repeated_input"
    if set(operands(original)) - set(digits):
        return "outside_input"
    if calculate(original) != rhs or rhs != literal(r["final"]):
        return "reference_error"
    return "eligible"


def history(rows):
    stats = collect(check(r, literal(r["final"])) for r in rows)
    keys = (
        "marked",
        "without_operation",
        "no_equation",
        "unequal",
        "undefined",
        "near",
        "last_match",
        "sound",
        "substantive",
    )
    severe = []
    for r in rows:
        for j, t in enumerate(r["equations"]):
            tree, y = equation(t)
            if calculate(tree) != y:
                severe.append([r["index"], j + 1])
    info = dict(
        items=len(rows),
        groups=len({r["group"] for r in rows}),
        inconsistent=severe,
        counts={k: stats[k] for k in keys},
    )
    if rows[0]["source"] == SV:
        alt = alternates(rows)
        info.update(
            symbolic_input=dict(Counter(selection(r) for r in rows)),
            different_questions=dict(groups=len(alt), items=sum(r["group"] in alt for r in rows)),
        )
    return info


def symbolic_match(r, result, summary):
    kind = selection(r)
    if kind != "eligible":
        return kind
    if not summary["valid_form"]:
        return "missing_or_extra_equations"
    v, _ = equation(result["equations"][0])
    if not binary(v):
        return "numeric_only"
    if summary["undefined"]:
        return "undefined"
    if set(operands(v)) - {literal(n) for n in r["digits"]}:
        return "other_numbers"
    hist, _ = equation(r["equations"][0])
    try:
        return "equivalent" if equivalent(hist, v) else "not_equivalent"
    except ValueError:
        return "complexity_limit"


def evaluate(r, output):
    if set(output) != set(VARIANTS):
        raise ValueError("Expected both response modes")
    answer = literal(r["final"])
    direct, listed = (output[v] for v in VARIANTS)
    a = check(direct, answer)
    b = check(listed, answer, one=r["source"] == SV)
    flags = dict(
        **b,
        direct_correct=a["correct"],
        direct_readable=a["final_given"],
        direct_pure=a["final_given"] and not a["marked"] and not a["invalid_lines"] and direct["bare"],
        direct_empty=a["no_equation"] and not a["invalid_lines"] and not a["final_given"],
        listed_empty=b["no_equation"] and not b["invalid_lines"] and not b["final_given"],
        direct_tokens=direct["tokens"],
        listed_tokens=listed["tokens"],
        direct_clip=direct["clipped"],
        listed_clip=listed["clipped"],
        listed_label=listed["labeled"],
        both_given=a["final_given"] and b["final_given"],
        both_correct=a["correct"] and b["correct"],
        listed_only=not a["correct"] and b["correct"],
        direct_only=a["correct"] and not b["correct"],
        neither=not a["correct"] and not b["correct"],
        listed_parsed=b["valid_form"] and b["final_given"],
        has_error=bool(b["unequal"] or b["undefined"]),
        correct_valid=b["correct"] and b["valid_form"],
        correct_missing_evidence=b["correct"] and not b["valid_form"],
        sound_no_answer=b["sound"] and not b["final_given"],
        fully_listed=b["valid_form"] and listed["labeled"],
    )
    if r["source"] == SV:
        code = symbolic_match(r, listed, b)
        flags["eligible"] = selection(r) == "eligible"
        flags["comparable"] = code in ("equivalent", "not_equivalent")
        flags["equivalent"] = code == "equivalent"
        flags["verified_comparable"] = flags["comparable"] and b["verified"]
        flags["verified_not_equivalent"] = code == "not_equivalent" and b["verified"]
        flags["verified_equivalent"] = code == "equivalent" and b["verified"]
    else:
        code = None
    return flags, code


def paired(rows, keys, *, bootstrap=False):
    if not rows:
        return None
    statistics = collect(rows)
    n = len(rows)
    plus = statistics["listed_only"]
    minus = statistics["direct_only"]
    delta = (plus - minus) / n
    summary = dict(
        n=n,
        direct=statistics["direct_correct"],
        listed=statistics["correct"],
        both=statistics["both_correct"],
        neither=statistics["neither"],
        listed_only=plus,
        direct_only=minus,
        difference=delta,
    )
    if bootstrap:
        import numpy as np

        from .metrics import rand

        # The empirical distribution of paired differences has just three values.
        draws = rand("arithmetic", "paired", keys).multinomial(
            n, [plus / n, minus / n, (n - plus - minus) / n], size=DRAWS
        )
        summary["interval"] = np.quantile((draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975]).tolist()
    return summary


def collapsed(rows, stats):
    groups = defaultdict(list)
    for r, s in zip(rows, stats, strict=True):
        groups[r["group"]].append(s)

    def avg(k):
        return fmean(fmean(int(z[k]) for z in v) for v in groups.values())

    direct = avg("direct_correct")
    listed = avg("correct")
    return dict(
        groups=len(groups),
        direct=direct,
        listed=listed,
        difference=listed - direct,
        all_listed_correct=sum(all(z["correct"] for z in v) for v in groups.values()),
        all_direct_correct=sum(all(z["direct_correct"] for z in v) for v in groups.values()),
    )


def model_summary(rows, model, results):
    name = rows[0]["source"]
    stats = [x for x, k in results]
    counter = collect(stats)
    if counter["correct"] != sum(counter[k] for k in ("listed_only", "both_correct")) or (
        sum(counter[k] for k in ("listed_only", "direct_only", "both_correct", "neither")) != len(rows)
    ):
        raise ValueError("Nonexclusive response conditions")
    summary = dict(
        counts=counter,
        primary=paired(stats, [model, name], bootstrap=name == GSM),
        readable=paired(
            [z for z in stats if z["both_given"]], [model, name, "readable"], bootstrap=name == GSM
        ),
        fully_formatted=paired(
            [z for z in stats if z["direct_pure"] and z["fully_listed"]], [model, name, "format"]
        ),
        unclipped=paired(
            [z for z in stats if not (z["direct_clip"] or z["listed_clip"])], [model, name, "full"]
        ),
    )
    if name == SV:
        groups = alternates(rows)
        idx = [j for j, r in enumerate(rows) if r["group"] in groups]
        sub = [stats[j] for j in idx]
        summary.update(
            by_body=collapsed(rows, stats),
            without_reference_disagreement=paired(
                [z for z, r in zip(stats, rows, strict=True) if selection(r) != "reference_error"], ""
            ),
            different_questions=dict(by_body=collapsed([rows[j] for j in idx], sub), overall=paired(sub, "")),
            symbolic=dict(Counter(k for _, k in results)),
        )
    return summary


def aggregate(dataset, answers):
    if len(answers) != sum(SETS.values()):
        raise ValueError("Repeated or missing arithmetic questions")
    byid = {}
    for a in answers:
        if set(a["models"]) != set(MODELS) or a["case"] in byid:
            raise ValueError("Missing generator, or repeated response")
        byid[a["case"]] = a["models"]
    if set(byid) != {r["case"] for rows in dataset.values() for r in rows}:
        raise ValueError("Unexpected archive keys")
    report = {}
    for src, rows in dataset.items():
        models = [byid[r["case"]] for r in rows]
        scores = {m: [evaluate(r, a[m]) for r, a in zip(rows, models, strict=True)] for m in MODELS}
        arms = {m: model_summary(rows, m, scores[m]) for m in MODELS}
        overlap = {}
        for key in ("correct", "verified", "direct_correct", "coherent_wrong", "correct_with_error"):
            count = Counter(sum(scores[m][i][0][key] for m in MODELS) for i in range(len(rows)))
            overlap[key] = [count[i] for i in range(len(MODELS) + 1)]
        report[src] = dict(arms=arms, overlap=overlap, items=len(rows))
    return dict(repetitions=DRAWS, records=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("history", "results"))
    stage = cli.parse_args().stage
    rows = reconcile()
    report = (
        {k: history(v) for k, v in rows.items()}
        if stage == "history"
        else aggregate(rows, list(read(PREDICTED)))
    )
    save_json(HOME / (stage + ".json"), report)
    print("Reconciled", stage, sum(map(len, rows.values())))
