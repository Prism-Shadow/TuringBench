"""Export numeric paired observations without raw conversation, audio or raster content."""

from __future__ import annotations

import argparse
import math
from collections import Counter

from . import actions, motion, pixels, programs, quality, speech, writing
from .catalog import (
    ACTIONS,
    DATA,
    IMAGES,
    SINGLE,
    STUDIES,
    domain_table,
    save_json,
    sha256,
    vector,
)
from .common import read, write

HELD = {"test", "external"}


def names(d):
    if d in ACTIONS:
        return actions.ACTION_NAMES
    if d in writing.TEXT_DOMAINS:
        return writing.TEXT_NAMES
    if d in IMAGES:
        return pixels.IMAGE_NAMES
    if d == "speech":
        return speech.SPEECH_NAMES
    if d == "python":
        return programs.CODE_NAMES
    if d in STUDIES["editing"]:
        return motion.MOTION_NAMES
    raise KeyError(d)


def scale(d, features):
    key = (
        "units"
        if d in writing.TEXT_DOMAINS
        else "n_events"
        if d in ACTIONS
        else {"speech": "seconds", "python": "n_nodes", "finished-video": "spacing"}.get(
            d, "edges" if d in IMAGES else None
        )
    )
    return key if key in features else None


def extract(r, value):
    d = r["domain"]
    if r.get("precomputed"):
        return value
    if d in writing.TEXT_DOMAINS:
        return writing.features(value)
    if d in IMAGES:
        return pixels.features(value, d)
    if d == "python":
        return programs.features(value)
    if d in ACTIONS:
        return actions.features(value, d)
    raise ValueError(f"Unexpected raw input {d}")


def public_source(source):
    # Preserve the collection key but not original filenames for individually crawled works.
    return source.split("/")[0] if "/" in source and not source.startswith("eli5/") else source


def transforms(r):
    d = r["domain"]
    if d == "game-cooperation":
        streams = [r[side]["events"] for side in ("human", "ai")]
        active = [[e for e in seq if e[0] != "W"] for seq in streams]
        n = min(80, *map(len, active))
        if n >= 30:
            yield "active", [actions.features({"events": seq[:n]}, d) for seq in active]
        # Compare the same joint timeline after collapsing ineffective motion into a no-op.
        harmonized = [[], []]
        for left, right in zip(*streams, strict=True):
            a, b = ["W" if ev[4] else ev[0] for ev in (left, right)]
            for i, (x, y, v) in enumerate(((a, b, left), (b, a, right))):
                harmonized[i].append([x, y, v[2], v[3] if not v[4] else 0, 0])
        yield "no_op", [actions.features({"events": seq}, d) for seq in harmonized]
    for tag in ("plain", "jpeg", "narrow", "paraphrase", "synonym"):
        if all(tag + "_" + side in r for side in ("human", "ai")):
            yield tag, [extract(r, r[tag + "_" + k]) for k in ("human", "ai")]
    if d in writing.TEXT_DOMAINS:
        pair = [r["human"], r["ai"]]
        plain = [writing.stripped(t) for t in pair]
        if all(plain):
            yield "stripped", [writing.features(t) for t in plain]
        n = min(48, *(len(writing.TOKEN.findall(t)) for t in pair))
        if n >= 3:
            yield "equal", [writing.features(writing.prefix(t, n)) for t in pair]
    if d in IMAGES and not r.get("precomputed"):
        yield "jpeg", [pixels.features(pixels.jpeg(pixels.decode_rgb(r[k])), d) for k in ("human", "ai")]


def metadata(r):
    flags = dict(r.get("flags", {}))
    for k in (
        "clipped",
        "status",
        "matched",
        "preview_mae",
        "n_text",
        "n_shots",
        "transforms_removed",
        "verified",
        "duration_gap",
        "rates",
        "edl",
        "alt_edl",
        "cuts",
    ):
        if k in r:
            flags[k] = r[k]
    if "styles" in r:
        flags["marks"] = {tag: style["mark"] for tag, style in r["styles"].items()}
    return flags


def build(r, columns, tables, semantic):
    record = {k: r[k] for k in ("case", "group", "lang", "year", "split", "model")}
    record["source"] = public_source(r["source"])
    if "ai_source" in r:
        record["ai_source"] = public_source(r["ai_source"])
    flags = metadata(r)
    if flags:
        record["audit"] = flags
    primary = [extract(r, r[k]) for k in ("human", "ai")]
    record["x"] = [vector(columns, v) for v in primary]
    if r["split"] in HELD:
        checks = quality.check_pair(r, primary, tables, semantic)
        record["checks"] = checks
        extra = {}
        if "alternative" in r:
            alt = extract(r, r["alternative"])
            extra[r["alt_model"]] = vector(columns, alt)
            record["other_checks"] = {
                r["alt_model"]: quality.check_pair(r, [primary[0], alt], other="alternative")
            }
        for name, v in sorted(r.get("variants", {}).items()):
            alt = extract(r, v)
            extra[name] = vector(columns, alt)
            if tables is not None:
                results = quality.check_pair({**r, name: v}, [primary[0], alt], tables, semantic, other=name)
                # There is no training dictionary for these unseen generators.
                results.pop("reuse", None)
                record.setdefault("other_checks", {})[name] = results
        if extra:
            record["other"] = extra
        stress = {tag: [vector(columns, v) for v in pair] for tag, pair in transforms(r)}
        if stress:
            record["stress"] = stress
    return record


def singles(d, columns):
    slug = SINGLE[d]
    totals = Counter()

    def samples():
        for r in read(f"work/{slug}.jsonl.gz"):
            if not set(r) <= {"case", "group", "model", "source", "x", "y"}:
                raise ValueError("Unexpected field in supplemental file")
            totals[r["model"]] += 1
            yield {**r, "x": vector(columns, r["x"])}

    path = DATA / f"{slug}.jsonl.gz"
    write(path, samples())
    return {"file": path.name, "sha256": sha256(path), "counts": dict(totals)}


def package(study):
    records = list(read(f"work/{study}.jsonl.gz"))
    semantic = {}
    if study in {"text", "abstracts", "qa"}:
        semantic = {r["case"]: r["results"] for r in read(f"work/{study}-semantic.jsonl.gz")}
        if set(semantic) != {r["case"] for r in records if r["split"] in HELD}:
            raise ValueError("Semantic check coverage does not match the evaluation partition")
    if set(r["domain"] for r in records) != set(STUDIES[study]):
        raise ValueError("Check study domain list")
    for d in STUDIES[study]:
        data = sorted((r for r in records if r["domain"] == d), key=lambda r: r["case"])
        print("export", d, len(data), flush=True)
        if len({r["case"] for r in data}) != len(data):
            raise ValueError("Case key collision")
        if len({r["group"] for r in data}) != len({(r["group"], r["split"]) for r in data}):
            raise ValueError("Group appears in two partitions")
        columns = sorted(extract(data[0], data[0]["human"]))
        labels = names(d)
        fields = {k: labels[k] for k in columns}
        tables = quality.bank(data) if d in writing.TEXT_DOMAINS else None
        counts = Counter()
        outcomes = set()
        groups = set()

        def rows():
            for r in data:
                if not 0 < r["year"] < 2022:
                    raise ValueError("Non-historical example")
                record = build(r, columns, tables, semantic.get(r["case"]))
                for key, vals in record.get("checks", {}).items():
                    if not all(math.isfinite(v) for v in vals):
                        raise ValueError(f"Invalid check {key}")
                    outcomes.add(key)
                counts[r["split"]] += 1
                groups.add((r["split"], r["group"]))
                yield record

        path = DATA / f"{d}.jsonl.gz"
        write(path, rows())
        record = dict(
            domain=d,
            **domain_table()[d],
            columns=columns,
            description=fields,
            scale=scale(d, columns),
            checks={k: (labels | quality.SPECIAL)[k] for k in sorted(outcomes)},
            counts=dict(counts),
            groups=dict(Counter(p for p, _ in groups)),
            revision=1,
            sha256=sha256(path),
        )
        if d in SINGLE:
            record["supplement"] = singles(d, columns)
        save_json(DATA / "schema" / f"{d}.json", record)
        print(d, counts, path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=sorted(STUDIES), nargs="+")
    opts = parser.parse_args()
    for name in opts.study:
        package(name)
