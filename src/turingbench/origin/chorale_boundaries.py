"""Post hoc phrase-boundary audit of the four-part study. No change to fitted scores."""

from __future__ import annotations

import argparse
import csv
import itertools
import re
from zipfile import ZipFile

from .catalog import load_json, save_json, sha256
from .chorale_archive import ARCHIVES, BASE, member, records
from .chorale_measure import TABLE
from .chorale_score import PAIRS, analyze, kern_token
from .common import RAW

CONTEXT = BASE / "historical-flags.json"
REPORT = BASE / "boundary-check.json"
RULES = ("original", "after_hold_removed", "large_leap_removed", "both_removed", "step_only")


def separators(text):
    """Report markings at the exact transition, before projecting to a sixteenth grid."""
    ends = [0] * 4
    held = [False] * 4
    boundaries = {}
    for line in text.splitlines():
        if not line or line.startswith("!"):
            continue
        tick = min(ends)
        if line.startswith(("*", "=")):
            if (line.startswith("=") and any(x in line for x in (":", "!", "||", "=="))) or re.match(
                r"^\*>[A-Z]\b", line
            ):
                boundaries.setdefault(tick, {})["section"] = True
            continue
        if all(held) and len(set(ends)) == 1:
            boundaries.setdefault(tick, {})["fermata"] = True
        for j, token in enumerate(line.split("\t")):
            if token != ".":
                held[j] = ";" in token
                ends[j] += kern_token(token)[1]
    return boundaries


def marked(archive):
    for sample in records():
        if sample["panel"] != "bach":
            break
        if "satb" not in sample:
            continue
        key = sample["id"]
        name = "kern/chor" + key.split("-")[-1] + ".krn"
        text = member(archive, name).decode("utf8")
        marking = separators(text)
        number = re.search(r"^!!!SCT: (.+)$", text, re.M)
        for slot, i, j, interval in analyze(sample["satb"])[1]:
            found = marking.get((sample["start"] + slot) * 2, {})
            yield dict(
                id=key,
                bwv=number[1].strip() if number else None,
                slot=slot,
                voices=[i, j],
                grid=sample["start"] + slot,
                interval_class=interval,
                fermata=found.get("fermata", False),
                section=found.get("section", False),
            )


def context():
    name = "sapp-2021.zip"
    if sha256(RAW / name) != ARCHIVES[name]:
        raise ValueError("Different digital edition")
    with ZipFile(RAW / name) as archive:
        save_json(CONTEXT, list(marked(archive)))


def without(voices):
    nums = [0] * 5
    dens = [0] * 5
    run = 1
    for before, after in itertools.pairwise(zip(*voices, strict=True)):
        if before == after:
            run += 1
            continue
        delta = [a - b for a, b in zip(after, before, strict=True)]
        for i, j in PAIRS:
            if not (delta[i] and delta[j]):
                continue
            is_parallel = delta[i] == delta[j] and abs(after[i] - after[j]) % 12 in (0, 7)
            small = max(abs(delta[i]), abs(delta[j])) < 12
            for k, valid in enumerate((True, run < 4, small, run < 4 and small, True)):
                if valid:
                    dens[k] += 1
                    if is_parallel and (k != 4 or abs(delta[i]) <= 2):
                        nums[k] += 1
        run = 1
    return list(zip(nums, dens, strict=True))


def study():
    with TABLE.open(encoding="utf8", newline="") as f:
        expected = {r["id"]: (int(r["parallel_n"]), int(r["parallel_of"])) for r in csv.DictReader(f)}
    by = {}
    historic = load_json(CONTEXT)
    marked_ids = []
    for sample in records():
        if "satb" not in sample:
            continue
        counts = without(sample["satb"])
        if counts[0] != expected.pop(sample["id"]):
            raise ValueError("Baseline mismatch")
        if sample["panel"] == "bach":
            marked_ids.extend([sample["id"]] * counts[0][0])
        target = by.setdefault(
            sample["panel"],
            {name: dict(pieces=0, any=0, events=0, opportunities=0, empty=0, mean=0.0) for name in RULES},
        )
        for name, (events, n) in zip(RULES, counts, strict=True):
            record = target[name]
            record["pieces"] += 1
            record["any"] += int(events > 0)
            record["events"] += events
            record["opportunities"] += n
            record["empty"] += int(n == 0)
            record["mean"] += events / max(1, n)
    if marked_ids != [r["id"] for r in historic] or expected:
        raise ValueError("Historical occurrence list differs")
    for panel in by.values():
        for rec in panel.values():
            rec["mean"] /= rec["pieces"]
    save_json(
        REPORT,
        dict(
            results=by,
            fermata=sum(x["fermata"] for x in historic),
            section=sum(x["section"] for x in historic),
            either=sum(x["fermata"] or x["section"] for x in historic),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("context", "study"))
    args = parser.parse_args()
    if args.job == "context":
        context()
    else:
        study()
