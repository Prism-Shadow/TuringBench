"""Construct date-controlled comparable windows and anonymous paired data for additional genres."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from . import genres as g
from . import genres_cache as cache
from . import genres_history as history
from .catalog import load_json, save_json, sha256
from .common import read, split_for, uid, write
from .samples_text import eligible
from .writing import TOKEN

WORK = cache.WORK / "matched"
BASE = WORK / "existing.jsonl.gz"
SKIP = WORK / "cross-genre.json"
VERSION = g.VERSION


def identity(text):
    return uid("window-80", TOKEN.findall(text.lower()))


def record(genre):
    return WORK / (genre + ".jsonl.gz")


def index(genre):
    return WORK / (genre + ".json")


class HumanIndex:
    """Full Jaccard comparison on any shared shingle. Avoid order-dependent approximate hashes."""

    def __init__(self):
        self.titles = set()
        self.exact = set()
        self.windows = []
        self.inverted = defaultdict(list)

    def accept(self, title, text):
        k = history.canon(title)
        words = TOKEN.findall(text.lower())
        seq = tuple(words)
        if k in self.titles:
            return "same_title"
        if seq in self.exact:
            return "same_text"
        shingles = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
        if not shingles:
            raise ValueError("Too few units for near-duplicate filtering")
        match = Counter(ix for s in shingles for ix in self.inverted.get(s, ()))
        if any(3 * common >= len(shingles) + self.windows[i] for i, common in match.items()):
            return "similar"
        self.titles.add(k)
        self.exact.add(seq)
        for s in shingles:
            self.inverted[s].append(len(self.windows))
        self.windows.append(len(shingles))
        return None


def select_human(genre, rows, historical):
    ledger = Counter()
    seen = HumanIndex()
    kept = {}
    for row in sorted(rows, key=lambda r: uid(VERSION, "order", r["id"])):
        source = row["id"]
        matches = historical.get(source)
        if not matches:
            ledger["not_linked"] += 1
            continue
        if len({r["group"] for r in matches}) != 1:
            ledger["ambiguous_group"] += 1
            continue
        raw = row["generation"]
        if genre == "recipes":
            steps = {r["steps"] for r in matches}
            if len(steps) != 1:
                raise ValueError("Ambiguous directions")
            raw = next(iter(steps))
        try:
            excerpt, _ = g.window(raw, genre)
        except ValueError as exc:
            ledger[str(exc)] += 1
            continue
        if not history.canon(row["title"]) or not eligible(row["title"], excerpt):
            ledger["filter"] += 1
            continue
        skip = seen.accept(row["title"], excerpt)
        if skip:
            ledger[skip] += 1
            continue
        group = uid(VERSION, genre, matches[0]["group"])
        kept[source] = dict(
            case=uid(VERSION, genre, source),
            group=group,
            split=split_for(group),
            human=excerpt,
            year=min(r["year"] for r in matches),
            archives=sorted({r["archive"] for r in matches}),
            ai=[None] * len(g.CONFIGS),
        )
    ledger["kept"] = len(kept)
    if sum(ledger.values()) != len(rows):
        raise ValueError("Unexpected historical denominator")
    return kept, ledger


def collect(genre):
    src = cache.cache(genre, True)
    rows = list(read(src))
    titles = {r["id"]: r["title"] for r in rows}
    db = load_json(history.path(genre))
    meta = db["metadata"].copy()
    if meta.pop("input") != sha256(src) or len(titles) != meta["candidates"] or len(rows) != len(titles):
        raise ValueError("Stale source links")
    items, ledger = select_human(genre, rows, db["records"])
    counts = [Counter() for _ in g.CONFIGS]
    encountered = set()
    owners = {}
    conflicts = set()
    references = {identity(r["human"]) for r in items.values()}
    for row in read(cache.cache(genre, False)):
        source = row["source_id"]
        j = g.CONFIGS.index((row["model"], row["decoding"], row["repetition_penalty"]))
        if row["title"] != titles[source] or (source, j) in encountered:
            raise ValueError("Duplicate or unmatched generation")
        encountered.add((source, j))
        if source not in items:
            continue
        try:
            excerpt, _ = g.window(row["generation"], genre)
        except ValueError as exc:
            counts[j][str(exc)] += 1
            continue
        if not eligible(excerpt):
            counts[j]["filter"] += 1
            continue
        ident = identity(excerpt)
        if ident in references:
            counts[j]["historical_copy"] += 1
            continue
        if owners.setdefault(ident, source) != source:
            conflicts.add(ident)
        items[source]["ai"][j] = excerpt
    if len(encountered) != len(rows) * len(g.CONFIGS):
        raise ValueError("Missing generation conditions")
    same = Counter()
    for r in items.values():
        for j, text in enumerate(r["ai"]):
            if text and identity(text) in conflicts:
                counts[j]["multiple_questions"] += 1
                r["ai"][j] = None
        group = [identity(s) for s in r["ai"] if s]
        same["available"] += len(group)
        same["excess_in_same_question"] += len(group) - len(set(group))
    write(record(genre), sorted(items.values(), key=lambda r: r["case"]))
    save_json(
        index(genre),
        dict(data=sha256(record(genre)), source=meta, human=ledger, exclusions=counts, repeats=same),
    )
    print(genre, ledger, same, flush=True)


def existing():
    """Only detect exact collisions against the archived heads of the twelve original text domains."""
    from .fragments import PRIVATE
    from .writing import TEXT_DOMAINS

    known = set()
    for domain in sorted(TEXT_DOMAINS):
        for row in read(PRIVATE / (domain + ".jsonl.gz")):
            for item in row["inputs"]:
                source = "".join(item["parts"])
                for mode in ("books", "recipes"):
                    try:
                        txt, _ = g.window(source, mode)
                    except ValueError:
                        continue
                    known.add(identity(txt))
    write(BASE, sorted(known))
    print("primary text endpoints", len(known), flush=True)


def separate():
    existing()
    previous = set(read(BASE))
    seen = {}
    remove = set()
    older = set()
    audit = {}
    for domain in cache.GENRES:
        meta = load_json(index(domain))
        if sha256(record(domain)) != meta["data"]:
            raise ValueError("Stale comparisons")
        audit[domain] = meta["data"]
        for r in read(record(domain)):
            for text in [r["human"], *r["ai"]]:
                if not text:
                    continue
                h = identity(text)
                if h in previous:
                    older.add(h)
                if seen.setdefault(h, domain) != domain:
                    remove.add(h)
    save_json(SKIP, dict(archive=audit, earlier=len(older), cross=len(remove), drop=sorted(remove | older)))
    print("cross-genre", len(remove), "earlier", len(older), flush=True)


def primary(case, items):
    available = [j for j in g.PRIMARY if items[j] is not None]
    return min(available, key=lambda j: uid(VERSION, "reference", case, j), default=None)


def publish(genre):
    meta = load_json(index(genre))
    cross = load_json(SKIP)
    if sha256(record(genre)) != meta["data"] or meta["data"] != cross["archive"][genre]:
        raise ValueError("Refresh cross-genre overlap audit")
    blocked = set(cross["drop"])
    count = Counter()
    groups = defaultdict(set)
    paired = Counter()
    complete = Counter()
    available = [0] * len(g.CONFIGS)
    repeated = Counter()
    conditions = Counter()
    exclusions = meta["exclusions"]
    total = 0

    def measured():
        nonlocal total
        for r in read(record(genre)):
            if identity(r["human"]) in blocked:
                repeated["human"] += 1
                for j, t in enumerate(r["ai"]):
                    if t:
                        exclusions[j]["removed_prompt"] = exclusions[j].get("removed_prompt", 0) + 1
                continue
            values = {}
            for j, t in enumerate(r["ai"]):
                if t is None:
                    continue
                if identity(t) in blocked:
                    repeated["synthetic"] += 1
                    exclusions[j]["other_source"] = exclusions[j].get("other_source", 0) + 1
                    r["ai"][j] = None
                    continue
                if t not in values:
                    values[t] = g.features(t)
                r["ai"][j] = values[t]
                available[j] += 1
            r["human"] = g.features(r["human"])
            c = r["case"]
            s = r["split"]
            count[s] += 1
            groups[s].add(r["group"])
            r["primary"] = primary(c, r["ai"])
            if r["primary"] is not None:
                paired[s] += 1
                conditions[str(r["primary"])] += 1
            if all(r["ai"]):
                complete[s] += 1
            total += 1
            if total % 200 == 0:
                print(genre, total, flush=True)
            yield r

    write(g.archive(genre), measured())
    if any(
        sum(reasons.values()) + n != meta["human"]["kept"]
        for reasons, n in zip(exclusions, available, strict=True)
    ):
        raise ValueError("Unaccounted examples")
    meta.update(
        version=VERSION,
        domain=genre,
        counts=count,
        groups={k: len(t) for k, t in groups.items()},
        available=available,
        paired=paired,
        complete=complete,
        primary=conditions,
        cross_archive=repeated,
        columns=g.COLS,
        configurations=g.CONFIGS,
        raidsource=cache.HASH,
        data=sha256(g.archive(genre)),
    )
    save_json(g.index(genre), meta)
    if sum(1 for _ in g.checked(genre)) != total:
        raise ValueError("Failed to verify public export")
    print(genre, "all", total, "paired", paired, "complete", complete, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "separate", "publish"))
    p.add_argument("--genre", choices=cache.GENRES)
    arg = p.parse_args()
    if arg.stage == "separate":
        separate()
    else:
        for d in (arg.genre,) if arg.genre else cache.GENRES:
            (collect if arg.stage == "collect" else publish)(d)
