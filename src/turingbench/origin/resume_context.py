"""Conditionally predict the next edited document without reading identities, names or contents."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import groupby

from .resume_archive import NAMES

MICROS = 1_000_000
GAP = 300 * MICROS
POLICIES = ("edits", "sequence", "events")
STATES = ("no_save_seen", "saved", "closed")
MAX_CHOICES = 3


def span(now, then):
    return -1 if then is None else math.log1p((now - then) / MICROS)


@dataclass
class Document:
    edits: int = 0
    changed: int = 0
    last: int | None = None
    gap: int | None = None
    run: int = 0
    since: int | None = None
    marks: dict = field(default_factory=dict)

    def observe(self, t, n, repeated):
        if self.last is not None:
            self.gap = t - self.last
        self.last = t
        self.edits += 1
        self.changed += n
        if repeated:
            self.run += 1
        else:
            self.run = 1
            self.since = t

    def status(self):
        # A simultaneous marker has no reliable order relative to an edit.
        if self.last is None:
            raise ValueError("Unedited candidate")
        if self.marks.get("close", -1) > max(self.last, self.marks.get("open", -1)):
            return 2
        return int(self.marks.get("save", -1) > self.last)

    def base(self, now):
        return [
            math.log1p(self.edits),
            math.log1p(self.changed),
            math.log1p(self.run),
            span(now, self.last),
            span(self.last, self.since),
            span(self.gap, 0) if self.gap is not None else -1,
        ]

    def extra(self, now):
        return (
            [span(now, self.marks.get(key)) for key in NAMES[1:]]
            + [int(self.marks.get(k, -1) > self.last) for k in NAMES[1:]]
            + [int(self.status() == 2)]
        )


@dataclass
class Question:
    doc: int
    options: tuple
    features: dict
    counts: tuple
    jumps: tuple
    status: int | None
    statuses: tuple = ()

    def target(self, y):
        return self.options.index(y) if y in self.options else MAX_CHOICES


class History:
    def __init__(self):
        self.docs = defaultdict(Document)
        self.moves = Counter()
        self.from_doc = Counter()
        self.to_doc = Counter()
        self.visited = set()
        self.recent = []
        self.switches = 0
        self.last_time = None

    def edit(self, now, key, changes):
        if self.last_time is not None and (now <= self.last_time or now - self.last_time > GAP):
            raise ValueError("Restart the memory on ambiguous timestamps or a long gap")
        prev = self.recent[0] if self.recent else None
        current = self.docs[key]
        if prev is not None and prev != key:
            self.moves[prev, key] += 1
            self.to_doc[key] += 1
            self.from_doc[prev] += 1
            self.switches += 1
        current.observe(now, changes, key == prev)
        self.visited.add(key)
        options = tuple(v for v in self.recent if v != key)[:MAX_CHOICES]
        self.recent = [key, *options]
        gap = span(now, self.last_time)
        self.last_time = now
        if len(options) < MAX_CHOICES:
            return Question(key, options, {}, (), (), None)
        counts = tuple(self.docs[k].edits for k in options)
        jumps = tuple(self.moves[key, k] for k in options)
        base = [math.log1p(changes), gap] + current.base(now)
        moves = [math.log1p(self.switches), len(self.visited), self.to_doc[key], self.from_doc[key]]
        extra = current.extra(now)
        for k in options:
            base.extend(self.docs[k].base(now))
            moves.extend([self.moves[key, k], self.moves[k, key], self.to_doc[k], self.from_doc[k]])
            extra.extend(self.docs[k].extra(now))
        features = dict(edits=base, sequence=base + moves, events=base + moves + extra)
        states = tuple(self.docs[k].status() for k in options)
        return Question(key, options, features, counts, jumps, states[0], states)

    def mark(self, now, doc, name):
        if name not in NAMES[1:]:
            raise ValueError("Unsupported operation")
        self.docs[doc].marks[name] = now


def opportunities(events, report, *, continuations=False):
    """One frozen query per edit. A future edit supplies a label, never an input feature."""
    memory = History()
    previous = None
    last = -1
    for now, block in groupby(events, key=lambda r: r[0]):
        if now < 0 or now < last:
            raise ValueError("Non-chronological events")
        last = now
        edit = Counter()
        passive = []
        for _, a, k, n in block:
            if a == 0:
                if k in edit:
                    report["same_document_tie"] += 1
                edit[k] += n
                report["edits"] += 1
            else:
                passive.append((k, NAMES[a]))
        if len(edit) > 1:
            report["tied_across_documents"] += len(edit)
            if previous:
                report["next_ambiguous"] += 1
            memory = History()
            previous = None
            continue
        if edit:
            report["unique_times"] += 1
            doc, changes = next(iter(edit.items()))
            if previous is not None:
                elapsed = now - memory.last_time
                if elapsed > GAP:
                    report["next_late"] += 1
                    memory = History()
                elif previous.doc == doc:
                    report["same"] += 1
                    if continuations and len(previous.options) == MAX_CHOICES:
                        yield previous, MAX_CHOICES + 1, elapsed
                else:
                    n = len(previous.options)
                    report["switched"] += 1
                    report[f"candidates_{n}"] += 1
                    y = previous.target(doc)
                    if doc not in memory.visited:
                        report[f"new_{n}"] += 1
                    elif y == MAX_CHOICES:
                        report[f"older_{n}"] += 1
                    else:
                        report[f"named_{n}"] += 1
                    if n == MAX_CHOICES:
                        yield previous, y, elapsed
            previous = memory.edit(now, doc, changes)
        for k, name in passive:
            memory.mark(now, k, name)
    if previous:
        report["last"] += 1


def verify(audit):
    if audit["unique_times"] + audit["same_document_tie"] + audit["tied_across_documents"] != audit["edits"]:
        raise ValueError("Unaccounted edit rows")
    if audit["unique_times"] != sum(
        audit[k] for k in ("next_ambiguous", "next_late", "same", "switched", "last")
    ):
        raise ValueError("Missing next events")
    if sum(audit[f"candidates_{i}"] for i in range(MAX_CHOICES + 1)) != audit["switched"]:
        raise ValueError("Missing transitions")
    for i in range(MAX_CHOICES + 1):
        if audit[f"candidates_{i}"] != sum(audit[f"{k}_{i}"] for k in ("new", "older", "named")):
            raise ValueError("Missing destination")
