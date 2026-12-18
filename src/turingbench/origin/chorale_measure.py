"""Count observable events in fixed excerpts and keep shared upper-voice melodies together."""

from __future__ import annotations

import csv
from collections import Counter
from operator import itemgetter

from .chorale_archive import BASE, PANEL, records
from .chorale_score import NAMES, analyze, melody
from .common import uid

TABLE = BASE / "measurements.csv"
ROWS = (
    "id",
    "panel",
    "group",
    "fold",
    "section",
    "bpm",
    "max_error_3750",
    "heard",
    "recognized",
    "fifth",
    "octave",
)
FIELDS = [*ROWS, *[f"{name}_{key}" for name in NAMES for key in ("n", "of")]]


class Melodies:
    """Equate repeated pitch trajectories after collapsing sustained notes and removing the key."""

    def __init__(self):
        self.representatives = {}
        self.phrases = {}

    def root(self, item):
        parents = self.representatives
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def add(self, item, voice):
        if item in self.representatives:
            raise ValueError("Repeated key")
        self.representatives[item] = item
        delta = melody(voice)
        for pos in range(max(1, len(delta) - 11)):
            phrase = bytes(step + 128 for step in delta[pos : pos + 12])
            other = self.phrases.setdefault(phrase, item)
            if other == item:
                continue
            a, b = self.root(item), self.root(other)
            if a != b:
                self.representatives[max(a, b)] = min(a, b)


def extract(sample):
    counts, events = analyze(sample["satb"])
    fifth = sum(1 for e in events if e[-1] == 7)
    result = {k: sample.get(k, "") for k in ("id", "panel", "section", "bpm", "max_error_3750")}
    result.update(fifth=fifth, octave=len(events) - fifth)
    if sample["panel"] == "ks":
        result["heard"], result["recognized"] = sample["votes"][-1]
    for name, (num, den) in counts.items():
        result[name + "_n"] = num
        result[name + "_of"] = den
    return result


def generate():
    family = Melodies()
    data = []
    for sample in records():
        if "satb" not in sample:
            continue
        family.add(sample["id"], sample["satb"][0])
        data.append(extract(sample))
    family.phrases.clear()
    for row in data:
        group = uid("chorale-melody", family.root(row["id"]))
        row.update(group=group, fold=int(uid("chorale-fold", group), 16) % 5)
    return data


def save():
    rows = generate()
    with TABLE.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=itemgetter("id")))
    for panel in PANEL:
        group = [r for r in rows if r["panel"] == panel]
        print(
            panel, len(group), len({r["group"] for r in group}), Counter(r["fold"] for r in group), flush=True
        )
    sizes = Counter(r["group"] for r in rows)
    print(len(sizes), "groups", max(sizes.values()), "largest", flush=True)


if __name__ == "__main__":
    save()
