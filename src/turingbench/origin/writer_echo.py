"""Fixed reference-library tests for short phrases in independent Chinese prose and fiction."""

from __future__ import annotations

import argparse
from collections import Counter

from . import writer_inputs as wi
from . import writer_source as source
from . import writing
from .catalog import load_json, save_json, sha256
from .common import read, uid, write

VERSION = "writer-echo-v1"
DATA = source.HOME / "echo.jsonl.gz"
META = source.HOME / "echo.json"
OUT = wi.RESULT / "echo.json"
SIZES = (6, 8, 10)
SPLITS = ("main", "check")
MODES = ("loose", "compact", "unprompted")
REDUCED = ("drop1", "drop10", "singleton", "strict")
DRAWS = 2000


def split(ids, repeat):
    cases = sorted(ids, key=lambda c: (uid(VERSION, repeat, c), c))
    i = len(cases) // 2
    return cases[:i], cases[i:]


def windows(text, width, size, prompts):
    matches = list(writing.TOKEN.finditer(text.lower()))[:width]
    tokens = tuple(m.group() for m in matches)
    if len(tokens) != width:
        raise ValueError("Expected the same width on all sides")
    loose = list(source.grams(tokens, size))
    compact = [
        g for j, g in enumerate(loose) if matches[j + size - 1].end() - matches[j].start() == sum(map(len, g))
    ]
    return dict(loose=loose, compact=compact, unprompted=[g for g in compact if g not in prompts])


def library(repo):
    counts = Counter(g for case in repo for g in set(case))
    frequent = sorted(
        (g for g, n in counts.items() if n >= 2),
        key=lambda g: (-counts[g], uid(VERSION, "frequency", g)),
    )
    return counts, {g: i for i, g in enumerate(frequent)}


def query(words, bank, *, reduced):
    counts, ranking = bank
    observed = [counts[g] for g in words]
    result = dict(positions=len(words), hits=sum(k > 0 for k in observed), peak=max(observed, default=0))
    if reduced:
        single = observed.count(1)
        result.update(
            singleton=single,
            strict=single if result["peak"] < 2 else 0,
            **{f"drop{n}": sum(counts[g] > 0 and ranking.get(g, n) >= n for g in words) for n in (1, 10)},
        )
    return result


def inputs():
    tasks = {v["case"]: v for v in wi.jobs()}
    history = {v["case"]: v for v in read(wi.PUBLIC)}
    receipt = load_json(wi.ANSWERS)
    replies = {}
    if set(history) != set(tasks) or len({j["group"] for j in tasks.values()}) != len(tasks):
        raise ValueError("Unexpected writer sample")
    if sha256(wi.PUBLIC) != receipt["measurements"]:
        raise ValueError("Unexpected writer checks")
    for m in wi.MODELS:
        if sha256(source.GENERATIONS / (m + ".jsonl")) != receipt["models"][m]:
            raise ValueError("Changed writer generations")
        replies[m] = wi.challenge_generate.read_existing(m, tasks, source.GENERATIONS)
        if set(replies[m]) != set(tasks):
            raise ValueError("Missing responses")
    texts = {
        k: {wi.HUMAN: v["human"], **{m: replies[m][k]["answer"] for m in wi.MODELS}} for k, v in tasks.items()
    }
    return tasks, history, texts


def package():
    tasks, rows, texts = inputs()
    items = []
    metadata = {}
    for size in SIZES:
        contexts = {g for v in tasks.values() for g in source.grams(wi.terms(v["context"]), size)}
        for d in source.DOMAINS:
            keys = sorted(k for k, t in tasks.items() if t["domain"] == d)
            for side in wi.SIDES:
                slices = {k: windows(texts[k][side], rows[k]["width"], size, contexts) for k in keys}
                if size == 6:
                    original = wi.reuse({k: v["loose"] for k, v in slices.items()})
                    for k in keys:
                        if any(rows[k]["sides"][side]["matched"][j] != x for j, x in original[k].items()):
                            raise ValueError("Different reference-wide measurements")
                for repeat in SPLITS:
                    base, selected = split(keys, repeat)
                    for arm in MODES:
                        tag = f"{d}/{repeat}/{size}/{side}/{arm}"
                        bank = library(slices[k][arm] for k in base)
                        counts, rank = bank
                        metadata[tag] = dict(
                            documents=len(base),
                            queries=len(selected),
                            distinct=len(counts),
                            frequent=len(rank),
                            peak=max(counts.values(), default=0),
                        )
                        for k in selected:
                            counters = query(slices[k][arm], bank, reduced=arm == "unprompted")
                            items.append(dict(case=k, tag=tag, counts=counters))
    write(DATA, items)
    save_json(
        META, dict(version=VERSION, archive=sha256(wi.PUBLIC), measurements=sha256(DATA), libraries=metadata)
    )


def validate(result, profile, arm, n):
    full = set(REDUCED) if arm == "unprompted" else set()
    if set(result) != {"hits", "positions", "peak"} | full or not all(
        type(x) is int for x in result.values()
    ):
        raise ValueError("Expected non-identifying integer counts")
    peak = result["peak"]
    if (
        not 0 <= result["hits"] <= result["positions"] <= n
        or not 0 <= peak <= profile["peak"] <= profile["documents"]
        or bool(peak) != bool(result["hits"])
        or (
            full
            and not (
                0 <= result["singleton"] <= result["drop10"] <= result["drop1"] <= result["hits"]
                and result["strict"] == (result["singleton"] if peak < 2 else 0)
                and (peak >= 2 or result["singleton"] == result["hits"])
                and (profile["frequent"] > 10 or result["drop10"] == result["singleton"])
            )
        )
    ):
        raise ValueError("Inconsistent writer counts")


def lookup():
    index = load_json(META)
    if (
        index["version"] != VERSION
        or index["measurements"] != sha256(DATA)
        or index["archive"] != sha256(wi.PUBLIC)
    ):
        raise ValueError("Different reference library")
    rows = {r["case"]: r for r in read(wi.PUBLIC)}
    data = {}
    for item in read(DATA):
        k, tag, counts = item["case"], item["tag"], item["counts"]
        if set(item) != {"case", "tag", "counts"} or k in data.setdefault(tag, {}):
            raise ValueError("Duplicate or unknown writer observations")
        data[tag][k] = counts
    checked = {}
    for d in source.DOMAINS:
        ids = [k for k, v in rows.items() if v["domain"] == d]
        for repeat in SPLITS:
            base, selected = split(ids, repeat)
            for size in SIZES:
                for side in wi.SIDES:
                    for arm in MODES:
                        tag = f"{d}/{repeat}/{size}/{side}/{arm}"
                        r = index["libraries"][tag]
                        results = data.pop(tag)
                        if (
                            set(results) != set(selected)
                            or r["documents"] != len(base)
                            or r["queries"] != len(selected)
                            or not 0 <= r["frequent"] <= r["distinct"]
                        ):
                            raise ValueError("Mismatched writer selection")
                        for k, t in results.items():
                            n = max(0, rows[k]["width"] + 1 - size)
                            validate(t, r, arm, n)
                            if arm == "loose" and t["positions"] != n:
                                raise ValueError("Missing positions")
                        checked[tag] = results
    if data or set(checked) != set(index["libraries"]):
        raise ValueError("Unknown writer analysis")
    return checked


def summary():
    from .metrics import paired

    data = lookup()
    results = {}
    for d in source.DOMAINS:
        for repeat in SPLITS:
            for size in SIZES:
                for mode in (*MODES, *REDUCED):
                    arm, key = ("unprompted", mode) if mode in REDUCED else (mode, "hits")
                    panel = {s: data[f"{d}/{repeat}/{size}/{s}/{arm}"] for s in wi.SIDES}
                    keys = sorted(panel[wi.HUMAN])
                    values = {s: [t[k][key] > 0 for k in keys] for s, t in panel.items()}
                    measurements = {
                        s: dict(
                            matches=sum(values[s]),
                            windows=sum(t[k][key] for k in keys),
                            positions=sum(t[k]["positions"] for k in keys),
                        )
                        for s, t in panel.items()
                    }
                    comparisons = {
                        m: paired(
                            keys, values[wi.HUMAN], values[m], (VERSION, d, repeat), draws=DRAWS, tests=False
                        )
                        for m in wi.MODELS
                    }
                    results[f"{d}/{repeat}/{size}/{mode}"] = dict(
                        n=len(keys), observations=measurements, comparisons=comparisons
                    )
    save_json(OUT, dict(details=sha256(META), draws=DRAWS, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("package", "summary"))
    if p.parse_args().mode == "package":
        package()
    else:
        summary()
