"""Sensitivity of cross-title repetition to discarded gaps, prompt wording and reference pool."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from statistics import mean

from . import movie_archive as h
from . import movie_words as w
from .catalog import save_json, sha256
from .common import read, uid, write

FILE = h.HOME / "continuous.jsonl.gz"
STUDY = h.OUT / "continuous.json"
METHODS = ("intact", "inner")
REFS = ("same", "other")
HAN = re.compile(r"[\u3400-\u9fff]")


def strip_matches(seq, matcher):
    """Characters preserve their indices in the NFKC text through both substitutions."""
    i = 0
    keep = []
    for hit in matcher.finditer("".join(c for _, c in seq)):
        keep.extend(seq[i : hit.start()])
        i = hit.end()
    return keep + seq[i:]


def contiguous(text, pattern, omitted, width):
    x = unicodedata.normalize("NFKC", text)
    seq = [(i, c) for i, c in enumerate(x) if not c.isspace()]
    seq = strip_matches(strip_matches(seq, pattern), w.RATING)
    chars = [(i, c) for i, c in seq if HAN.fullmatch(c)][:width]
    compact = "".join(c for _, c in chars)
    if compact != w.redact(text, pattern)[:width]:
        raise ValueError("Unexpected movie window")
    good = []
    inside = []
    for j, t in enumerate(w.shingles(compact, 6)):
        if chars[j + 5][0] - chars[j][0] != 5 or t in omitted:
            continue
        good.append(t)
        if j >= 12:
            inside.append(t)
    return dict(intact=good, inner=inside)


def omitted(prompt):
    return set(w.shingles(unicodedata.normalize("NFKC", prompt), 6))


def index(terms):
    """The first document has an integer group. Negative means seen in at least two movies."""
    out = {}
    for group, seq in terms:
        if group < 0:
            raise ValueError("Expected nonnegative film index")
        for g in seq:
            if g not in out:
                out[g] = group
            elif out[g] != group:
                out[g] = -1
    return out


def overlap(query, film, ref):
    return sum(ref.get(g, film) != film for g in query)


def generated():
    from . import movie_comparisons as rows

    rows.public_meta()
    titles = rows.pattern()
    known = list(read(rows.OPEN))
    id_map = {r["case"]: r["original"] for r in read(h.SAMPLE)}
    groups = {name: i for i, name in enumerate(sorted({q["group"] for q in known}))}
    human = h.sourced("human")
    by_model = defaultdict(list)
    for q in known:
        if q["width"] >= h.MIN_HAN:
            by_model[q["model"]].append(q)
    for m, values in sorted(by_model.items()):
        predictions = h.sourced(m, human)
        body = {r["case"]: r["text"] for r in read(h.SAMPLE)}
        by_cond = defaultdict(lambda: defaultdict(list))
        for q in values:
            k = q["case"]
            draft = predictions[id_map[k]]
            p = q["prompt"]
            if draft["condition"] != p:
                raise ValueError("Prompt condition changed")
            drop = omitted(draft["prompt"])
            item = dict(
                order=uid("cine-reference", k),
                case=k,
                group=q["group"],
                film=groups[q["group"]],
                positions=q["width"] - 5,
                human=contiguous(body[k], titles, drop, q["width"]),
                output=contiguous(draft["text"], titles, drop, q["width"]),
            )
            by_cond[p][item["film"]].append(item)
        for group in by_cond.values():
            for a in group.values():
                a.sort(key=lambda r: r["order"])
        source = by_cond["personal"]
        targets = [r for film in sorted(source) for r in source[film]]
        sums = defaultdict(Counter)
        sizes = {}
        for other, bank in sorted(by_cond.items()):
            if other == "personal":
                continue
            n = {f: min(len(v), len(bank.get(f, []))) for f, v in source.items()}
            sizes[other] = sum(n.values())
            for method, library in (("same", source), ("other", bank)):
                for side in ("human", "output"):
                    for mode in METHODS:
                        terms = index(
                            (f, r[side][mode]) for f, z in n.items() for r in library.get(f, [])[:z]
                        )
                        for x in targets:
                            sums[x["case"]][f"{side}_{mode}_{method}"] += overlap(
                                x[side][mode], x["film"], terms
                            )
        if len(sizes) != 9:
            raise ValueError("Missing reference pool")
        for x in targets:
            yield dict(
                model=m,
                case=x["case"],
                group=x["group"],
                positions=x["positions"],
                trials=9,
                sizes=sizes,
                totals=sums[x["case"]],
            )


def prepare():
    write(FILE, generated())


def report():
    from . import movie_comparisons as rows

    source = rows.public_meta()
    coll = defaultdict(list)
    systems = defaultdict(list)
    balanced = {}
    for r in read(FILE):
        k = (r["model"], r["case"])
        if k in balanced or len(r["sizes"]) != 9 or r["trials"] != 9 or len(r["totals"]) != 8:
            raise ValueError("Duplicate or incomplete comparison")
        n = r["positions"] * r["trials"]
        if n <= 0 or any(v < 0 or v > n for v in r["totals"].values()):
            raise ValueError("Invalid repetition count")
        balanced[k] = r["group"]
        values = {key: t / n for key, t in r["totals"].items()}
        coll[r["group"], r["model"]].append(values)
        systems[r["model"]].append(r["sizes"])
    expected = {
        (x["model"], x["case"]): x["group"]
        for x in read(rows.OPEN)
        if x["prompt"] == "personal" and x["width"] >= h.MIN_HAN
    }
    if not balanced or expected != balanced:
        raise ValueError("Wrong target panel")

    def averages(seq):
        return {k: mean(item[k] for item in seq) for k in seq[0]}

    byfilm = defaultdict(list)
    for (g, m), pieces in coll.items():
        byfilm[g].append(averages(pieces))
    if any(any(q != v[0] for q in v) for v in systems.values()):
        raise ValueError("Unequal reference sizes")
    avg = averages([averages(v) for v in byfilm.values()])
    save_json(
        STUDY,
        dict(
            sha256=sha256(FILE),
            base=source["observations"],
            pairs=len(balanced),
            groups=len(byfilm),
            cells=len(coll),
            equal_film=avg,
            reference_counts={k: v[0] for k, v in systems.items()},
        ),
    )
    print(len(balanced), avg, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "report"))
    (prepare if p.parse_args().phase == "prepare" else report)()
