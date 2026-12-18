"""Report blind assessor instability as well as direction. No use for training or cross-validation."""

from __future__ import annotations

import csv

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import RESULTS, STUDIES, matrix, save_json
from .common import read
from .metrics import adjust_bh, paired
from .writing import TEXT_DOMAINS


def ballot(record):
    a, b = record["first"], record["second"]
    first = int(np.argmax(a["p"]))
    second = (1, 0, 2)[int(np.argmax(b["p"]))]
    return {
        "stable": first if first == second else 3,
        "position": int({first, second} == {0, 1}),
        "strict": bool(a["format"] and b["format"]),
        "mass": (a["mass"] + b["mass"]) / 2,
        "soft_diff": (a["p"][1] - a["p"][0] + b["p"][0] - b["p"][1]) / 2,
    }


def describe(votes):
    n = len(votes)
    return dict(
        n=n,
        human=sum(v["stable"] == 0 for v in votes),
        ai=sum(v["stable"] == 1 for v in votes),
        tie=sum(v["stable"] == 2 for v in votes),
        inconsistent=sum(v["stable"] == 3 for v in votes),
        position=sum(v["position"] for v in votes),
        strict=sum(v["strict"] for v in votes),
        mean_choice_mass=float(np.mean([v["mass"] for v in votes])),
        mean_soft_diff=float(np.mean([v["soft_diff"] for v in votes])),
    )


def compare_votes(labels, first, second, key):
    h = [a["stable"] == b["stable"] == 0 for a, b in zip(first, second)]
    m = [a["stable"] == b["stable"] == 1 for a, b in zip(first, second)]
    strict = [a["strict"] and b["strict"] for a, b in zip(first, second)]
    direction = paired(labels, h, m, ("assess", key))
    direction.pop("same")
    direction.pop("ai_higher")
    conflict = sum({a["stable"], b["stable"]} == {0, 1} for a, b in zip(first, second))
    total = len(first)
    stable = sum(h) + sum(m)
    direction.update(
        human_wins=sum(h),
        model_wins=sum(m),
        conflicting_stable=conflict,
        unresolved=total - stable,
        agreement_rate=stable / total,
        model_share_resolved=sum(m) / stable if stable else None,
        all_four_follow_format=sum(strict),
        strict_human=sum(a and b for a, b in zip(strict, h)),
        strict_model=sum(a and b for a, b in zip(strict, m)),
    )
    return direction


def process(d):
    groups = {r["case"]: r["group"] for r in matrix(d, ["test"])}
    judges = ("ministral", "phi" if d in TEXT_DOMAINS else "qvl")
    ballots = {}
    for judge in judges:
        records = list(read(RESULTS / "blind" / f"{d}-{judge}.jsonl.gz"))
        choices = {r["case"]: ballot(r) for r in records}
        if (
            len(records) != len(choices)
            or not set(choices) <= set(groups)
            or len(choices) != min(192, len(groups))
        ):
            raise ValueError(f"Incomplete or invalid test ballot {d} {judge}")
        ballots[judge] = choices
    ids = sorted(ballots[judges[0]])
    if ids != sorted(ballots[judges[1]]):
        raise ValueError("Assessors saw different cases")
    a, b = ([ballots[name][i] for i in ids] for name in judges)
    decision = compare_votes([groups[i] for i in ids], a, b, d)
    return dict(domain=d, judges={judges[0]: describe(a), judges[1]: describe(b)}, **decision)


def controls(d):
    groups = {r["case"]: r["group"] for r in matrix(d, ["test"])}
    judges = ("ministral", "phi" if d in TEXT_DOMAINS else "qvl")
    result = []
    for condition in ("same", "unrelated") if d in TEXT_DOMAINS else ("same",):
        expected = None
        for judge in judges:
            records = list(read(RESULTS / "blind" / f"{d}-{judge}-{condition}.jsonl.gz"))
            items = [(r["case"], r.get("other_case")) for r in records]
            if (
                not 0 < len(items) <= 48
                or len(set(items)) != len(items)
                or any(
                    k not in groups
                    or (condition == "unrelated" and (q not in groups or groups[q] == groups[k]))
                    for k, q in items
                )
                or expected is not None
                and expected != items
            ):
                raise ValueError("Invalid control comparison")
            expected = items
            votes = [ballot(r) for r in records]
            z = describe(votes)
            z["first_candidate"] = z.pop("human")
            z["second_candidate"] = z.pop("ai")
            z["expected"] = z["tie"] if condition == "same" else z["first_candidate"]
            z["expected_rate"] = z["expected"] / len(votes)
            result.append(dict(domain=d, condition=condition, judge=judge, **z))
    return result


def main():
    domains = sorted(
        [*TEXT_DOMAINS, *STUDIES["ui"], *STUDIES["chart"], *STUDIES["design"], *STUDIES["editing"]]
    )
    reports = [process(d) for d in domains]
    adjust_bh(reports)
    save_json(RESULTS / "preferences.json", reports)
    save_json(RESULTS / "judge-controls.json", [c for d in domains for c in controls(d)])
    fields = [
        "domain",
        "n",
        "groups",
        "human_wins",
        "model_wins",
        "unresolved",
        "conflicting_stable",
        "agreement_rate",
        "model_share_resolved",
        "all_four_follow_format",
        "strict_human",
        "strict_model",
        "diff",
        "lower",
        "upper",
        "p",
        "q",
    ]
    with (RESULTS / "preferences.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in reports:
            row = {k: r.get(k) for k in fields}
            row["lower"], row["upper"] = r["interval"]
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
