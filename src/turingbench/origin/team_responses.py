"""Observe actual displacement after a shared-space conflict, including missed opportunities."""

from __future__ import annotations

from collections import Counter

from . import games, teams
from .common import read, write

TARGET = teams.DATA / "team-responses.jsonl.gz"
LAG = 10
WINDOW = 300
CONDITIONS = ("conflict", "spaced", "other")
MOVES = {v: k for k, v in teams.DIRECTIONS.items()}


def movement(before, after):
    dx, dy = (int(q) - int(p) for p, q in zip(before, after, strict=True))
    if not dx and not dy:
        return None
    if (dx, dy) not in MOVES:
        raise ValueError("Unexpected player movement")
    return MOVES[dx, dy]


def positions(state):
    return tuple(tuple(p["position"]) for p in state["players"])


def direction_only(a, b, pair):
    return all(u in teams.DIRECTIONS for u in pair) and a == b and sum(abs(p - q) for p, q in zip(*a)) <= 2


def classify(data):
    before = data["state"][:WINDOW]
    after = data["next_state"][:WINDOW]
    current = list(map(positions, before))
    future = list(map(positions, after))
    pairs = [tuple(games.action(m) for m in joint) for joint in data["joint_action"][:WINDOW]]
    traversed = {pos for t in current + future for pos in t}
    kinds = []
    for s, t, p, q, both in zip(before, after, current, future, pairs, strict=True):
        kind = None
        if teams.conflict(s, t, both, traversed):
            kind = "conflict"
        elif direction_only(p, q, both):
            kind = "other"
        kinds.append(kind)
    steps = [
        tuple(movement(a, b) for a, b in zip(p, q, strict=True)) for p, q in zip(current, future, strict=True)
    ]
    for moves, recorded in zip(steps, pairs, strict=True):
        if any(m is not None and m != k for m, k in zip(moves, recorded, strict=True)):
            raise ValueError("Moved against input")
    return current, future, pairs, steps, kinds


def first_response(sequence, player, original):
    event = next((pair[player] for pair in sequence if pair[player] not in ("W", None)), None)
    if event is None:
        return "missing"
    return "same" if event == original else "different"


def entered(pos, pair, future, seat):
    targets = [teams.add(p, teams.DIRECTIONS[k]) for p, k in zip(pos, pair, strict=True)]
    if targets[0] != targets[1]:
        return "separate"
    for pair in future:
        if pair[seat] == targets[0]:
            return "first"
        if pair[1 - seat] == targets[0]:
            return "second"
    return "empty"


def responses(data, seat, reference):
    current, future, pairs, steps, kinds = classify(data)
    results = {k: Counter() for k in CONDITIONS}
    last = -LAG - 1
    for i, kind in enumerate(kinds):
        if not kind or i > 0 and kinds[i - 1] == kind:
            continue
        assigned = [kind]
        if kind == "conflict" and i > last + LAG:
            assigned.append("spaced")
            last = i
        for tag in assigned:
            entry = results[tag]
            entry["episodes"] += 1
            if i + 1 < len(kinds):
                for seat_label, player in enumerate((seat, 1 - seat)):
                    entry[f"repeat{seat_label}"] += int(pairs[i][player] == pairs[i + 1][player])
            if i + LAG >= len(kinds):
                entry["censored"] += 1
                continue
            prefix = slice(i + 1, i + LAG + 1)
            entry["complete"] += 1
            for key, values in (("input", pairs), ("move", steps), ("immediate", pairs[i + 1 : i + 2])):
                selection = values if key == "immediate" else values[prefix]
                a, b = [first_response(selection, p, pairs[i][p]) for p in (seat, 1 - seat)]
                # On the immediate tick a wait is a changed input, as in the first analysis.
                if key == "immediate":
                    a, b = ("different" if t == "missing" else t for t in (a, b))
                entry[f"{key}_{a}_{b}"] += 1
            entry["entered_" + entered(current[i], pairs[i], future[prefix], seat)] += 1
    check = results["conflict"]
    if check["episodes"] != reference["collision"].get("episodes", 0) or any(
        check[f"repeat{k}"] != reference["sides"][k].get("repeated", 0) for k in range(2)
    ):
        raise ValueError("Different original endpoints")
    return results


def collect():
    records = {v["case"]: v for v in read(teams.DATASET) if "common" in v["study"]}
    rows = []
    for cohort in teams.COHORTS:
        archive = teams.columns(cohort)
        for meta, indices in teams.sessions(archive, cohort):
            case = meta["case"]
            if len(indices) - int(cohort == teams.HH20) < WINDOW:
                if case in records:
                    raise ValueError("Unexpected exclusion")
                continue
            ref = records.pop(case)
            if any(ref[k] != v for k, v in meta.items()):
                raise ValueError("Different historical session")
            data = teams.continuous(archive, indices[: WINDOW + 1])
            evidence = responses(data, meta["seat"], ref["study"]["common"])
            rows.append(dict(case=case, **evidence))
        print("team follow-up", cohort, len(rows), flush=True)
        del archive
    if records:
        raise ValueError("Missing original windows")
    write(TARGET, rows)


if __name__ == "__main__":
    collect()
