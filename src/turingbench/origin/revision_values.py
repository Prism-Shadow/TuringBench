"""Reconcile literal omissions with a second, generator-masked reading of the same figures."""

from __future__ import annotations

import argparse
import itertools
import re
from collections import Counter
from pathlib import Path

from . import draft_study as study
from . import drafts
from .catalog import load_json, save_json, sha256
from .common import RELEASE, read, uid, write
from .metrics import paired

VERSION = "preserve-values-v1"
LABELS = ("words", "notation", "artifact", "omitted", "changed", "unclear")
MARKS = drafts.HOME / "value-review.jsonl.gz"
META = drafts.HOME / "value-index.json"
RESULTS = study.OUT / "values.json"
DRAWS = 2000


def ordering(rows):
    # Derive the order solely from public unlabelled case keys and locked missing counts.
    ids = []
    for i, r in enumerate(rows):
        if not r["request"]:
            continue
        for m in study.MODELS:
            count = r["common"] - r["sides"][m]["shared_kept"]
            if count:
                ids.append((uid(VERSION, r["case"], m), i, m, count))
    if len(set(k for k, *_ in ids)) != len(ids):
        raise ValueError("Repeated blind identifier")
    return sorted(ids)


def materials():
    tasks = {x["case"]: x for x in drafts.jobs()}
    data = drafts.subjects()
    observations = list(read(study.MEASURED))
    original = load_json(study.RECEIPT)
    answers = {}
    if original["measurements"] != sha256(study.MEASURED) or original["selection"] != sha256(
        drafts.SELECTION
    ):
        raise ValueError("Different selection")
    for m in study.MODELS:
        if original["models"][m] != sha256(drafts.GENERATIONS / (m + ".jsonl")):
            raise ValueError("Do not attach old judgements to new outputs")
        answers[m] = study.challenge_generate.read_existing(m, tasks, drafts.GENERATIONS)
    public = []
    notes = []
    for v, r in zip(data, observations, strict=True):
        if v["case"] != r["case"]:
            raise ValueError("Wrong paper order")
        public.append(dict(r, request=v["request"]))
    for number, (_, index, m, count) in enumerate(ordering(public), 1):
        r = data[index]
        response = answers[m][r["case"]]["answer"]
        shared = study.numerals(r["first"]) & study.numerals(r["last"])
        missing = shared - study.numerals(response)
        seq = list(dict.fromkeys(re.sub(r"[\\\s]", "", t) for t in study.NUMBER.findall(r["first"])))
        targets = [s for s in seq if s in missing]
        if len(targets) != count or len(shared) != observations[index]["common"]:
            raise ValueError("Incompatible numeric targets")
        notes.append(dict(index=number, first=r["first"], revision=response, targets=targets))
    return notes


def export(folder):
    path = folder.resolve()
    if path.is_relative_to(RELEASE.parents[1]) or path.is_relative_to(RELEASE):
        raise ValueError("Use a private local folder outside the checkout")
    packets = materials()
    path.mkdir(parents=True, exist_ok=False)
    write(path / "read-locally.jsonl", packets)
    write(path / "codes.jsonl", (dict(index=r["index"], labels=[""] * len(r["targets"])) for r in packets))
    print(len(packets), "anonymous revision packets")


def align(rows, records):
    assessed = {}
    for index, ((_, j, m, n), item) in enumerate(zip(ordering(rows), records, strict=True), 1):
        marks = item["labels"]
        if (
            set(item) != {"index", "labels"}
            or item["index"] != index
            or type(marks) is not list
            or len(marks) != n
            or set(marks) - set(LABELS)
        ):
            raise ValueError(f"Invalid review for packet {index}")
        r = rows[j]
        assessed[r["case"], m] = dict(index=index, case=r["case"], group=r["group"], source=m, labels=marks)
    return list(assessed.values())


def package(codes):
    if codes.resolve().is_relative_to(RELEASE.resolve()):
        raise ValueError("Use the anonymous private coding form")
    rows = study.inputs()
    result = align(rows, list(read(codes)))
    if len(materials()) != len(result):
        raise ValueError("Different review forms")
    write(MARKS, result)
    save_json(
        META,
        dict(
            version=VERSION,
            selection=sha256(drafts.SELECTION),
            responses=sha256(study.RECEIPT),
            marks=sha256(MARKS),
            review="ai-assistant",
            human_validation=False,
        ),
    )


def results():
    rows = study.inputs()
    marks = list(read(MARKS))
    meta = load_json(META)
    if meta != dict(
        version=VERSION,
        selection=sha256(drafts.SELECTION),
        responses=sha256(study.RECEIPT),
        marks=sha256(MARKS),
        review="ai-assistant",
        human_validation=False,
    ) or marks != align(rows, (dict(index=x["index"], labels=x["labels"]) for x in marks)):
        raise ValueError("Stale or unaligned value readings")
    cases = [r for r in rows if r["request"]]
    base = [r for r in cases if r["common"]]
    groups = [r["group"] for r in base]
    return (
        marks,
        groups,
        dict(
            version=VERSION,
            materials=sha256(META),
            draws=DRAWS,
            assignments=len(cases),
            papers=len(base),
            shared=sum(r["common"] for r in base),
        ),
    )


def crosscheck(cases, groups, model, flags):
    """Read both original submissions and the response in full, then inspect flags separately."""
    eligible = [
        r
        for r in cases
        if all(r["sides"][k]["present"] and not r["sides"][k]["truncated"] for k in ("first", "last", model))
    ]
    detection = study.compare(eligible, "last", model, DRAWS)
    wins = []
    for r in eligible:
        a, b = (r["sides"][k]["p"] for k in ("last", model))
        wins.append(0.5 if a == b else float(b > a))
    if wins:
        detection["paired_win"] = sum(wins) / len(wins)
    alert = {r["group"]: r["sides"][model]["label"] == "model" for r in cases if r["common"]}
    if set(groups) != set(alert):
        raise ValueError("Unpaired numeric readings")
    cells = {}
    for condition, indicators in flags.items():
        pairs = Counter((alert[g], flag) for g, flag in zip(groups, indicators, strict=True))
        cells[condition] = dict(
            both=pairs[True, True],
            only_reading=pairs[False, True],
            only_alert=pairs[True, False],
            neither=pairs[False, False],
        )
    return dict(full_reader=detection, alerts=cells)


def summary():
    marks, groups, hdr = results()
    by_model = {}
    cases = [r for r in study.inputs() if r["request"]]
    all_labels = Counter()
    values = {}
    for m in study.MODELS:
        selected = {r["group"]: r["labels"] for r in marks if r["source"] == m}
        total = Counter(v for labels in selected.values() for v in labels)
        all_labels.update(total)
        if set(selected) - set(groups) or len(groups) != len(set(groups)):
            raise ValueError("Unrecognized group")
        flags = {}
        for k, tag in [
            ("observed", {"omitted", "changed"}),
            ("include_unclear", {"omitted", "changed", "unclear"}),
        ]:
            flags[k] = [bool(tag.intersection(selected.get(g, []))) for g in groups]
        values[m] = flags
        by_model[m] = dict(
            **crosscheck(cases, groups, m, flags),
            readings=dict(total),
            manuscripts=len(selected),
            by_label={k: sum(k in v for v in selected.values()) for k in LABELS},
            with_issue={k: sum(x) for k, x in flags.items()},
        )
    differences = {
        f"{b}_minus_{a}": {
            k: paired(groups, values[a][k], values[b][k], (VERSION, "differences"), draws=DRAWS, tests=False)
            for k in values[a]
        }
        for a, b in itertools.combinations(study.MODELS, 2)
    }
    save_json(RESULTS, dict(**hdr, all_labels=dict(all_labels), models=by_model, comparisons=differences))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("export").add_argument("destination", type=Path)
    sub.add_parser("package").add_argument("codes", type=Path)
    sub.add_parser("summary")
    opts = p.parse_args()
    if opts.step == "export":
        export(opts.destination)
    elif opts.step == "package":
        package(opts.codes)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
