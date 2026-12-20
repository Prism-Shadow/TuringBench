"""Make movie-title-masked measurements on independently archived and controlled pairs."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict

from . import challenge_generate
from . import movie_archive as h
from . import movie_words as w
from .catalog import load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, write

CONTROLLED = h.HOME / "controlled.jsonl.gz"
OPEN = h.HOME / "published.jsonl.gz"
MATCHED = h.HOME / "generations.json"
EXTERNAL = h.HOME / "published.json"
H = "human"
SIDES = (H, *MODELS)


def sources():
    meta = h.ready()
    human = h.sourced(H)
    if any(sha256(h.csv_path(k)) != meta["archives"][h.csv_path(k).name] for k in (H, *h.SOURCES)):
        raise ValueError("Unverified C-ReD source")
    sample = {r["original"]: r for r in read(h.SAMPLE)}
    for name in h.SOURCES:
        for original, r in h.sourced(name, human).items():
            if original not in sample:
                continue
            control = sample[original]
            if r["film_title"] != control["title"] or h.trim(human[original]["text"]) != h.trim(
                control["text"]
            ):
                raise ValueError("Misaligned historical review")
            numbers = re.findall(r"\d+", r["prompt"].replace(r["film_title"], ""))
            target = int(numbers[-1])
            if not 100 <= target <= 180:
                raise ValueError("Unexpected target length")
            yield dict(
                model=name,
                prompt=r["condition"],
                target=target,
                case=control["case"],
                group=control["group"],
                year=control["year"],
                human=control["text"],
                output=r["text"],
            )


def pattern():
    return w.mask({r["film_title"] for r in h.sourced(H).values()})


def ownership(items):
    """Keyed lists of six-character windows, with the movie as the exclusion group."""
    all_groups = defaultdict(set)
    for group, grams in items.values():
        for term in set(grams):
            all_groups[term].add(group)
    return {
        case: dict(shared=sum(len(all_groups[t]) > 1 for t in terms), positions=len(terms))
        for case, (_, terms) in items.items()
    }


def published():
    clf = w.Words.load()
    titles = pattern()
    stats = Counter()
    pending = defaultdict(list)
    for row in sources():
        a = w.redact(row["human"], titles)
        b = w.redact(row["output"], titles)
        width = min(len(a), len(b), w.WINDOW)
        meta = {k: v for k, v in row.items() if k not in ("output", "human")}
        meta.update(width=width, screened=h.eligible(row["output"]))
        stats["pairs"] += 1
        if row["prompt"] == "personal":
            stats["personal"] += 1
        stats["sufficient" if width >= h.MIN_HAN else "short"] += 1
        for k, t in ((H, a), ("output", b)):
            facts = w.surface(row[k], titles, row["target"] if k == "output" else None)
            facts["han"] = len(t)
            if width >= h.MIN_HAN:
                facts["hit"] = clf.evaluate(row["group"], t[:width])["hit"]
                facts["grams"] = w.shingles(t[:width], 6)
            meta[k] = facts
        pending[row["model"], row["prompt"]].append(meta)
    if set(pending) != {(m, q) for m in h.SOURCES for q in h.TEMPLATES.values()}:
        raise ValueError("Missing published condition")
    for rows in pending.values():
        for k in (H, "output"):
            items = {r["case"]: (r["group"], r[k].pop("grams")) for r in rows if "grams" in r[k]}
            repeated = ownership(items)
            for r in rows:
                if r["case"] in items:
                    r[k].update(repeated[r["case"]])
    write(OPEN, (r for key in sorted(pending) for r in sorted(pending[key], key=lambda q: q["case"])))
    save_json(
        EXTERNAL,
        dict(selection=sha256(h.META), reference=sha256(w.REF_META), observations=sha256(OPEN), counts=stats),
    )
    print("published", stats, flush=True)


def controlled_inputs():
    tasks = {r["case"]: r for r in h.jobs()}
    outputs = {m: challenge_generate.read_existing(m, tasks, h.GENERATIONS) for m in MODELS}
    if any(set(v) != set(tasks) for v in outputs.values()):
        raise ValueError("Incomplete controlled generations")
    humans = {r["case"]: r for r in read(h.SAMPLE)}
    for pair in read(h.SCHEDULE):
        rows = []
        for side in ("low", "high"):
            key = pair[side]
            v = humans[key]
            texts = {H: v["text"], **{m: outputs[m][key]["answer"] for m in MODELS}}
            debug = {
                m: {f: outputs[m][key][f] for f in ("clipped", "tokens", "input_tokens")} for m in MODELS
            }
            rows.append(dict(case=key, stars=v["stars"], year=v["year"], side=side, texts=texts, debug=debug))
        yield pair, rows


def controlled():
    from . import movie_reuse as continuity

    forbidden = {r["case"]: continuity.omitted(r["instruction"]) for r in h.jobs()}
    clf = w.Words.load()
    titles = pattern()
    prepared = []
    for p, items in controlled_inputs():
        clean = {(r["side"], k): w.redact(t, titles) for r in items for k, t in r["texts"].items()}
        n = min(w.WINDOW, *(len(t) for t in clean.values()))
        contrasts = []
        for r in items:
            body = {k: r[k] for k in ("case", "year", "stars", "side")}
            body["scores"] = {}
            for k, text in r["texts"].items():
                scrub = clean[r["side"], k]
                values = dict(
                    w.surface(text, titles, p["target"]), han=len(scrub), nonempty=bool(text.strip())
                )
                values.update(r["debug"].get(k, {}))
                for cut, width in (("common", n), ("all", w.WINDOW)):
                    if cut == "common" and n < h.MIN_HAN:
                        continue
                    head = scrub[:width]
                    values[cut] = dict(
                        clf.evaluate(p["group"], head),
                        grams=w.shingles(head, 6),
                        retained=len(head),
                        **continuity.contiguous(text, titles, forbidden[r["case"]], width),
                    )
                body["scores"][k] = values
            contrasts.append(body)
        prepared.append(dict(**p, width=n, reviews=contrasts))
    for k in SIDES:
        for cut in ("common", "all"):
            readings = [
                (r["case"], p["group"], r["scores"][k][cut])
                for p in prepared
                for r in p["reviews"]
                if cut in r["scores"][k]
            ]
            grams = ownership({c: (group, v.pop("grams")) for c, group, v in readings})
            for method in continuity.METHODS:
                strict = ownership({c: (group, v.pop(method)) for c, group, v in readings})
                for c, _, v in readings:
                    v[method] = strict[c]["shared"]
            for c, _, v in readings:
                v.update(grams[c])
                if not 0 <= v["inner"] <= v["intact"] <= v["shared"] <= v["positions"]:
                    raise ValueError("Impossible linked windows")
    write(CONTROLLED, prepared)
    save_json(
        MATCHED,
        dict(
            selection=sha256(h.META),
            reference=sha256(w.REF_META),
            measurements=sha256(CONTROLLED),
            model_outputs={k: sha256(h.GENERATIONS / (k + ".jsonl")) for k in MODELS},
        ),
    )
    print("controlled", len(prepared), "common", sum(p["width"] >= h.MIN_HAN for p in prepared), flush=True)


def sample_pairs():
    """Each text is scored independently. These links never enter a model prompt."""
    for row in sources():
        if row["prompt"] == "personal":
            yield "published", row
    for p, items in controlled_inputs():
        for r in items:
            for m in MODELS:
                yield (
                    "controlled",
                    dict(
                        case=r["case"],
                        group=p["group"],
                        human=r["texts"][H],
                        model=m,
                        output=r["texts"][m],
                        year=r["year"],
                    ),
                )


def public_meta():
    x = load_json(EXTERNAL)
    if (
        x["selection"] != sha256(h.META)
        or x["reference"] != sha256(w.REF_META)
        or x["observations"] != sha256(OPEN)
    ):
        raise ValueError("Changed measurements for the published controls")
    return x


def controlled_meta():
    x = load_json(MATCHED)
    if (
        x["selection"] != sha256(h.META)
        or x["reference"] != sha256(w.REF_META)
        or x["measurements"] != sha256(CONTROLLED)
    ):
        raise ValueError("Changed measurements for the generated controls")
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("published", "controlled"))
    (published if p.parse_args().phase == "published" else controlled)()
