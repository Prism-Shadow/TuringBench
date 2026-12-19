"""Unpaired FED conversations. Never export dialogue, comments or individual judge identifiers."""

from __future__ import annotations

import argparse
import math
from collections import Counter

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

ARCHIVE = RAW / "fed/fed_data.json"
HASH = "8cf8b0ad5c60e6eee7261f643da10947dbf42fe4f17194e199d118e2a6ea06fd"
FILE = DATA / "ratings/fed.jsonl.gz"
OUTPUT = RESULTS / "fed.json"
SYSTEMS = ("Human", "Meena", "Mitsuku")
SIZES = dict(zip(SYSTEMS, (41, 40, 44), strict=True))
SURVEY = {
    "turn": {
        "Interesting": 2,
        "Engaging": 2,
        "Specific": 2,
        "Relevant": 2,
        "Correct": 2,
        "Semantically appropriate": 2,
        "Understandable": 1,
        "Fluent": 2,
        "Overall": 4,
    },
    "conversation": {
        "Coherent": 2,
        "Error recovery": 2,
        "Consistent": 1,
        "Diverse": 2,
        "Depth": 2,
        "Likeable": 2,
        "Understanding": 2,
        "Flexible": 2,
        "Informative": 2,
        "Inquisitive": 2,
        "Overall": 4,
    },
}
FIELDS = [(level, name, top) for level, names in SURVEY.items() for name, top in names.items()]
DRAWS = 5000
PERMUTATIONS = 19999


def histogram(votes, maximum):
    if len(votes) != 5:
        raise ValueError("FED expects five answers per question")
    counts = [0] * (maximum + 1)
    for v in votes:
        if type(v) is int and 0 <= v <= maximum:
            counts[v] += 1
        elif not (isinstance(v, str) and v.startswith("N/A")):
            raise ValueError("Unknown FED option")
    return counts


def extract():
    if sha256(ARCHIVE) != HASH:
        raise ValueError("Unexpected FED release")
    rows = load_json(ARCHIVE)
    if len(rows) != 500:
        raise ValueError("Unknown number of FED records")
    out = []
    distinct = set()
    for j in range(0, len(rows), 4):
        a, b, c, d = rows[j : j + 4]
        if (
            any(x["system"] != d["system"] for x in (a, b, c))
            or d.get("response")
            or c["context"] != d["context"]
        ):
            raise ValueError("Unexpected sequence of turns")
        for before, after in ((a, b), (b, c)):
            if not after["context"].startswith(before["context"] + "\n" + before["response"]):
                raise ValueError("Non-overlapping turns")
        private = "".join(i.casefold() for i in c["context"] + c["response"] if i.isalnum())
        if not private or private in distinct:
            raise ValueError("Duplicate conversation")
        distinct.add(private)

        def ratings(r, level):
            expected = SURVEY[level]
            if expected.keys() != r["annotations"].keys():
                raise ValueError("Wrong set of questions")
            return {k: histogram(r["annotations"][k], top) for k, top in expected.items()}

        out.append(
            dict(
                item=uid("fed-2021", j // 4),
                system=d["system"],
                turn=[ratings(r, "turn") for r in (a, b, c)],
                conversation=[ratings(d, "conversation")],
            )
        )
    if Counter(r["system"] for r in out) != SIZES:
        raise ValueError("Expected the 125-conversation file")
    write(FILE, sorted(out, key=lambda x: x["item"]))
    print("FED release", len(out), "dialogues", len(rows), "rating panels")


def ballots(row, level, name, maximum):
    panels = row[level]
    if len(panels) != (3 if level == "turn" else 1):
        raise ValueError("Wrong number of panels")
    for ans in panels:
        cells = ans[name]
        n = sum(cells)
        if (
            set(ans) != set(SURVEY[level])
            or len(cells) != maximum + 1
            or n > 5
            or any(type(x) is not int or x < 0 for x in cells)
        ):
            raise ValueError("Unknown vote histogram")
        yield n, sum(i * v for i, v in enumerate(cells)), sum(v * (v - 1) // 2 for v in cells)


def aggregate(rows, key):
    import numpy as np

    maximum = key[-1]
    values = []
    vote_total = valid = matches = pairs = panels = 0
    for row in rows:
        counts = list(ballots(row, *key))
        vote_total += 5 * len(counts)
        valid += sum(n for n, _, _ in counts)
        matches += sum(m for _, _, m in counts)
        pairs += sum(n * (n - 1) // 2 for n, _, _ in counts)
        measured = [s / n for n, s, _ in counts if n]
        panels += len(measured)
        values.append(
            [
                sum(measured) / len(measured) if measured else float("nan"),
                sum(s for _, s, _ in counts) / (5 * len(counts)),
                sum(s + maximum * (5 - n) for n, s, _ in counts) / (5 * len(counts)),
            ]
        )
    x, lo, hi = np.array(values).T
    return x, dict(
        conversations=len(x),
        scored=int(np.isfinite(x).sum()),
        panels=vote_total // 5,
        scored_panels=panels,
        votes=valid,
        unrated=vote_total - valid,
        mean=float(np.nanmean(x)),
        extremes=[float(lo.mean()), float(hi.mean())],
        same_votes=matches,
        pairs=pairs,
        agreement=matches / pairs if pairs else None,
    )


def weighted(w, x):
    import numpy as np

    numerator = w @ np.nan_to_num(x)
    denominator = w @ np.isfinite(x)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def distribution(x, system, draws):
    import numpy as np

    from .metrics import rand

    n = len(x)
    w = rand("fed-boot", system).multinomial(n, np.repeat(1 / n, n), size=draws)
    return weighted(w, x)


def permute(h, m, observed, system, n):
    import numpy as np

    from .metrics import rand

    joined = np.concatenate((h, m))
    if not np.isfinite(observed).all():
        raise ValueError("No comparison for a complete question")
    count = np.zeros(len(observed), int)
    rng = rand("fed-permutation", system)
    for start in range(0, n, 512):
        size = min(512, n - start)
        scores = rng.random((size, len(joined)))
        order = np.argpartition(scores, len(m) - 1, axis=1)
        w = np.zeros_like(scores)
        np.put_along_axis(w, order[:, : len(m)], 1, axis=1)
        diff = weighted(w, joined) - weighted(1 - w, joined)
        if not np.isfinite(diff).all():
            raise ValueError("Unavailable entire arm")
        count += (np.abs(diff) >= np.abs(observed) - 1e-12).sum(axis=0)
    return (count + 1) / (n + 1)


def summary():
    import numpy as np

    from .consistency import holm
    from .metrics import interval

    records = list(read(FILE))
    if (
        Counter(r["system"] for r in records) != SIZES
        or len({r["item"] for r in records}) != len(records)
        or any(set(r) != {"system", "item", "turn", "conversation"} for r in records)
    ):
        raise ValueError("Unexpected data structure")
    items = [
        dict(level=level, question=name, maximum=top, groups={}, comparison={}) for level, name, top in FIELDS
    ]
    matrices = {}
    boot = {}
    for name in SYSTEMS:
        rows = [r for r in records if r["system"] == name]
        vectors = []
        for k, entry in zip(FIELDS, items, strict=True):
            x, entry["groups"][name] = aggregate(rows, k)
            vectors.append(x)
        x = matrices[name] = np.column_stack(vectors)
        boot[name] = distribution(x, name, DRAWS)
    human = matrices["Human"]
    h_removed = weighted(1 - np.eye(len(human)), human)
    contrasts = []
    for name in SYSTEMS[1:]:
        m = matrices[name]
        actual = np.nanmean(m, axis=0) - np.nanmean(human, axis=0)
        p = permute(human, m, actual, name, PERMUTATIONS)
        for j, entry in enumerate(items):
            left, right = (entry["groups"][nm] for nm in ("Human", name))
            lo, hi = right["extremes"]
            diff = right["mean"] - h_removed[:, j]
            result = dict(
                diff=float(actual[j]),
                interval=interval(boot[name][:, j] - boot["Human"][:, j]),
                p=float(p[j]),
                omit_one_human=[float(diff.min()), float(diff.max())],
                all_missing_bounds=[lo - left["extremes"][1], hi - left["extremes"][0]],
            )
            if not math.isfinite(result["diff"]):
                raise ValueError("Invalid mean difference")
            entry["comparison"][name] = result
            contrasts.append(result)
    for point, p in zip(contrasts, holm([x["p"] for x in contrasts]), strict=True):
        point["holm"] = p
    # Descriptive paired contrast added after seeing both sets of means. Same scale, different questions.
    first = FIELDS.index(("turn", "Overall", 4))
    last = FIELDS.index(("conversation", "Overall", 4))
    levels = {}
    for name in SYSTEMS:
        x = matrices[name][:, last] - matrices[name][:, first]
        if not np.isfinite(x).all():
            raise ValueError("Missing overall impression")
        delta = boot[name][:, last] - boot[name][:, first]
        levels[name] = dict(mean=float(x.mean()), interval=interval(delta))
        if name == "Human":
            baseline = delta
        else:
            levels[name].update(
                minus_human=float(x.mean()) - levels["Human"]["mean"],
                interval_minus_human=interval(delta - baseline),
            )
    fields = sum((3 if x[0] == "turn" else 1) for x in FIELDS)
    valid = sum(v["votes"] for x in items for v in x["groups"].values())
    data = dict(
        source=HASH,
        data=sha256(FILE),
        file_counts=SIZES,
        paper_counts=dict(SIZES, Human=40),
        ballots=5 * fields * len(records),
        numeric=valid,
        draws=DRAWS,
        permutations=PERMUTATIONS,
        items=items,
        exploratory_conversation_minus_turn=levels,
    )
    save_json(OUTPUT, data)
    print(data["ballots"], valid, len(contrasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "summary"))
    step = parser.parse_args().step
    if step == "extract":
        extract()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
