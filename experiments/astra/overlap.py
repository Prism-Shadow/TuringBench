"""Search for copied passages across folds. A run of at least 80 normalized symbols always triggers a comparison."""

from collections import defaultdict

from core import (
    DATA,
    SOURCES,
    TASKS,
    WORK,
    canon,
    dump,
    index,
    load,
    read,
    require,
    save,
)
from corpus import DOCS, gather
from generation import CONTROLS, approved, session_records


def check(records):
    from difflib import SequenceMatcher

    bodies = {r["id"]: canon(r["text"]) for r in records}
    n = 72
    # Store evenly spaced anchors. Scan every starting position in any other fold.
    anchors = defaultdict(list)
    for row in records:
        text = bodies[row["id"]]
        for i in range(0, len(text) - n + 1, 9):
            anchors[text[i : i + n]].append(row["id"])
    meta = {r["id"]: r for r in records}
    candidates = set()
    for identifier, body in bodies.items():
        split = meta[identifier]["split"]
        for i in range(len(body) - n + 1):
            for other in anchors.get(body[i : i + n], ()):
                if meta[other]["split"] != split:
                    candidates.add(tuple(sorted([identifier, other])))
    logs = []
    for left, right in sorted(candidates):
        x, y = bodies[left], bodies[right]
        comp = SequenceMatcher(None, x, y, autojunk=False)
        blocks = [c for c in comp.get_matching_blocks() if c.size >= 36]
        longer = max((c.size for c in blocks), default=0)
        overlap = sum(c.size for c in blocks) / min(len(x), len(y))
        logs.append(
            dict(
                left=left,
                right=right,
                split_a=meta[left]["split"],
                split_b=meta[right]["split"],
                max_symbols=longer,
                coverage=round(overlap, 4),
                review=longer >= 160 or overlap >= 0.15,
            )
        )
    return dict(
        documents=len(meta),
        anchor=n,
        stride=9,
        guaranteed_length=n + 8,
        checks=len(logs),
        flagged=sum(x["review"] for x in logs),
        longest=max([x["max_symbols"] for x in logs] + [0]),
        comparisons=logs,
    )


def quarantine(sources):
    """Keep predetermined splits. Drop the lower-priority source, not just its text span."""
    pinned = set(load(DATA / "astra_plan.json"))
    report = check(list(sources.values()))
    rank = {"train": 0, "dev": 1, "cal": 2, "test": 3}
    blocked = set()
    for pair in report["comparisons"]:
        if pair["max_symbols"] < 80:
            continue
        a, b = pair["left"], pair["right"]
        if a in blocked or b in blocked:
            continue
        require(not {a, b} <= pinned, "Two preregistered prompts overlap")
        loser = min((a, b), key=lambda x: (x in pinned, rank[sources[x]["split"]], x))
        blocked.add(loser)
    report["excluded_source_ids"] = sorted(blocked)
    report["policy"] = (
        "Exclude a full source and its drafts if it shares an 80-symbol normalized passage across splits. Protect preselected session cases, then test > calibration > dev > training."
    )
    if (DATA / "source_quarantine.json").exists():
        require(load(DATA / "source_quarantine.json") == report, "quarantine would change")
    else:
        save(DATA / "source_quarantine.json", report)
    return blocked


if __name__ == "__main__":
    if DOCS.exists():
        docs = list(read(DOCS))
        dest = DATA / "passage_audit.json"
    else:
        sources = index(SOURCES)
        drafts = list(approved(CONTROLS).values()) + list(session_records(sources, index(TASKS)))
        docs, _ = gather(sources, drafts)
        dest = WORK / "passage_pilot.json"
    result = check(docs)
    save(dest, result)
    print(dump({k: v for k, v in result.items() if k != "comparisons"}))
