"""Recount the public paired trials without importing the analysis code."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1] / "research" / "origin24"


def records(name):
    with gzip.open(BASE / "data" / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def report(path):
    return json.loads((BASE / (path + ".json")).read_text(encoding="utf8"))


def test_verse_rhyme_and_within_opening_changes():
    book = report("data/verse/level")
    study = report("results/verse/results")
    data = records("verse/answers")
    assert len(data) == 2307
    seen = set()
    counts = defaultdict(Counter)
    for old, replies in zip(records("verse/history"), data, strict=True):
        assert old["case"] == replies["case"]
        answers = {"historical": old["lines"][1:]}
        for model, versions in replies["models"].items():
            for condition, item in versions.items():
                assert item["request"] not in seen
                seen.add(item["request"])
                if item["non_answer"]:
                    assert not item["lines"] and not item["strict"]
                proper = item["segments"] == [7, 7, 7] and item["nonhan"] == 0
                ok = proper and old["lines"][0] not in item["lines"]
                assert ok == item["strict"]
                answers[model + ("/hint" if condition == "hint" else "")] = item["lines"] if ok else None
        eligible = [book[old["target"]]] if old["target"] else book.values()
        hits = {}
        for name, lines in answers.items():
            hits[name] = 0
            if lines:
                endings = {lines[0][-1], lines[-1][-1]}
                hits[name] = int(len(endings) == 2 and any(endings.issubset(v["chars"]) for v in eligible))
        for name, mark in hits.items():
            if name == "historical":
                continue
            ref = name.split("/")[0] if "/" in name else "historical"
            counts[name][f"{hits[ref]}{mark}"] += 1
    assert len(seen) == 12123 and len(counts) == 6
    for name, tab in counts.items():
        contrast = study["differences"][name]
        assert all(tab[pair] == value for pair, value in contrast["joint"].items())
        assert (tab["01"] - tab["10"]) / tab.total() == pytest.approx(contrast["change"])


def test_verse_test_ordering_and_ties_from_public_probabilities():
    scores = report("results/verse/test")
    rows = records("verse/history")
    data = records("verse/answers")
    eligible = {
        r["case"]
        for r, g in zip(rows, data, strict=True)
        if r["split"] == "test" and all(x["plain"]["strict"] for x in g["models"].values())
    }
    predictions = scores["predictions"]
    assert set(predictions) == eligible
    for key in ("standard", "by_hint"):
        for model, result in scores[key].items():
            subset = [p for p in predictions.values() if key == "standard" or len(p) == 7]
            historical = [row["historical"]["probability"] for row in subset]
            generated = [row[model]["probability"] for row in subset]
            n = len(subset)
            summary = result["all"]
            assert summary["n"] == n
            wins = sum((x < y) + (x == y) / 2 for x in historical for y in generated)
            assert summary["auc"] == pytest.approx(wins / n**2)
            same = list(zip(historical, generated, strict=True))
            assert summary["ties"] == sum(a == b for a, b in same)
            assert summary["paired"] == pytest.approx(sum((a < b) + (a == b) / 2 for a, b in same) / n)
            assert summary["brier"] == pytest.approx(sum(x * x + (1 - y) ** 2 for x, y in same) / (2 * n))


def test_verse_same_rhyme_success_after_exact_line_filtering():
    scores = report("results/verse/test")["predictions"]
    controls = report("results/verse/controls")
    book = report("data/verse/level")
    seen = set()
    candidates = {}
    for row, replies in zip(records("verse/history"), records("verse/answers"), strict=True):
        if not all(x["plain"]["strict"] for x in replies["models"].values()):
            continue
        lines = {m: v["plain"]["lines"] for m, v in replies["models"].items()}
        lines["historical"] = row["lines"][1:]
        if row["split"] == "train":
            seen.update(line for text in lines.values() for line in text)
        if row["split"] == "test":
            candidates[row["case"]] = (row, lines)
    keep = {}
    for case, (row, lines) in candidates.items():
        if any(line in seen for text in lines.values() for line in text):
            continue
        allowed = [row["target"]] if row["target"] else list(book)
        passed = set()
        for name, (a, _, b) in lines.items():
            if a[-1] != b[-1] and any(
                a[-1] in book[k]["chars"] and b[-1] in book[k]["chars"] for k in allowed
            ):
                passed.add(name)
        keep[case] = passed
    assert len(keep) == controls["no_overlap"]["pairs"]
    for name, result in controls["exploratory"].items():
        sample = [scores[k] for k, passed in keep.items() if {name, "historical"} <= passed]
        assert len(sample) == result["both_pass"]["n"]
        pairs = [(a["historical"]["raw"], b[name]["raw"]) for a in sample for b in sample]
        area = sum((a < b) + (a == b) / 2 for a, b in pairs) / len(pairs)
        assert result["both_pass"]["auc"]["full"] == pytest.approx(area)


@pytest.mark.parametrize("model", ["q25", "q4", "phi"])
def test_meeting_sets_and_omitted_addressee(model):
    study = report("results/meetings/results")
    answers = records("meetings/" + model)
    scores = {(a["case"], a["goal"]): a["scores"] for a in answers}
    assert len(scores) == len(answers) == 11553
    by_kind = defaultdict(list)
    for r in records("meetings/opportunities"):
        by_kind[r["kind"]].append(r)
    for kind, rows in by_kind.items():
        for goal, result in study["systems"][model][kind].items():
            dist = Counter()
            exact = counted = observed = agreed = 0
            hits = 0.0
            for row in rows:
                values = []
                for i in range(3):
                    key = [743359, "four-person-meetings-1", goal, row["case"], i]
                    task = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()[:24]
                    (wait, speak), (speak2, wait2) = scores.pop((task, goal))
                    values.append((speak + speak2) - (wait + wait2))
                    agreed += (speak > wait and speak2 > wait2) or (wait > speak and wait2 > speak2)
                speakers = {i for i, d in enumerate(values) if d > 0}
                first = row["first"]
                actual = {first} - {-1}
                dist[len(speakers)] += 1
                exact += speakers == actual
                counted += len(speakers - {row["addressed"]})
                observed += len(actual - {row["addressed"]})
                if first >= 0 and values[first] == max(values):
                    hits += 1 / values.count(max(values))
            assert result["speakers"] == [dist[j] for j in range(4)]
            assert result["top"]["4000"]["highest"] == pytest.approx(hits)
            assert result["stable"] == agreed and result["exact_sets"] == exact
            assert result["counted_mean"] == pytest.approx(counted / len(rows))
            if goal == "recommend":
                main = study["primary"][model][kind]
                assert main["delta"] == pytest.approx((counted - observed) / len(rows))
    assert not scores
