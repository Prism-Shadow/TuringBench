"""Recover anonymous within-question wordplay ratings from the 2019 archived forms."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

TAG = "puns-2019-v1"
METRICS = {
    "fun": ("funniness_final.csv", 5, range(6)),
    "grammar": ("gramaticality_final.csv", 5, range(1, 6)),
    "pun": ("pun_success_final.csv", 3, range(1, 3)),
}
NAMES = ("joint", "retrieved", "swap", "topic", "smooth", "human")
ROOT = RAW / "puns"
HOME = DATA / "wordplay"
OUTPUT = RESULTS / "wordplay"
QUESTIONS = Path("work/wordplay/questions.jsonl.gz")
SURVEYS = HOME / "readers.jsonl.gz"
INDEX = OUTPUT / "inventory.json"


def canonical(sentence):
    return re.sub("[^a-z0-9]+", "", sentence.casefold())


def reference():
    return {
        canonical(" ".join(row["tokens"]))
        for part in ("dev", "test")
        for row in load_json(ROOT / f"data/semeval/hetero/{part}.json")
    }


def restore(row, i, scale):
    order = [int(v) for v in row[f"Input.order_info_{i}"].split("-")]
    if sorted(order) != list(range(len(NAMES))):
        raise ValueError("Unknown presentation order")
    answers = [None] * len(NAMES)
    options = [None] * len(NAMES)
    for j, index in enumerate(order, 1):
        text = row[f"Input.Sentence{i}_{j}"]
        value = int(row[f"Answer.Sentence{i}_{j}"])
        if (not text.strip() and index not in (3, 4)) or value not in scale:
            raise ValueError("Incomplete rating or different scale")
        answers[index] = value
        options[index] = text
    target = row[f"Input.Pun_word_{i}"]
    pair = row[f"Input.Pun_alter_{i}"]
    if not pair.startswith(target + "-") or not target:
        raise ValueError("Missing target")
    return dict(
        case=uid(TAG, pair), word=target, alternative=pair[len(target) + 1 :], options=options
    ), answers


def classes(options):
    return [options.index(o) for o in options]


def collect():
    corpus = reference()
    by_case = {}
    pages = defaultdict(dict)
    reverse = {}
    stats = {}
    for scale, (filename, expected, legal) in METRICS.items():
        raters = defaultdict(lambda: defaultdict(list))
        workers = set()
        with (ROOT / "MTurk_aggregate_results" / filename).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                worker = row["WorkerId"]
                workers.add(worker)
                key = []
                scores = []
                for i in (1, 2):
                    prompt, values = restore(row, i, legal)
                    case = prompt["case"]
                    if by_case.setdefault(case, prompt) != prompt:
                        raise ValueError("Changed candidate set between questionnaires")
                    if canonical(prompt["options"][-1]) not in corpus:
                        raise ValueError("Missing historical human reference")
                    key.append(case)
                    scores.append(values)
                raters[tuple(key)][worker].append(scores)
        for pair, raw in raters.items():
            # Input order across sheets and workers is intentionally not retained.
            groups = sorted(sorted(vals) for vals in raw.values())
            if sum(map(len, groups)) != expected or len(set(pair)) != 2:
                raise ValueError("Different rating count")
            for k in pair:
                if reverse.setdefault(k, pair) != pair:
                    raise ValueError("Unstable pair of questions")
            pages[pair][scale] = groups
        stats[scale] = dict(
            forms=len(raters),
            workers=len(workers),
            readers_per_page={str(k): v for k, v in Counter(map(len, raters.values())).items()},
            assignments=sum(sum(map(len, values.values())) for values in raters.values()),
            ratings=expected * len(raters) * 2 * len(NAMES),
        )
    rows = []
    for pair, results in sorted(pages.items()):
        trials = [
            dict(
                case=k,
                same_as=classes(by_case[k]["options"]),
                blank=[i for i, s in enumerate(by_case[k]["options"]) if not s.strip()],
            )
            for k in pair
        ]
        rows.append(dict(group=uid(TAG, "page", pair), trials=trials, surveys=results))
    write(SURVEYS, rows)
    write(QUESTIONS, (by_case[k] for k in sorted(by_case)))
    info = dict(
        version=TAG,
        surveys=stats,
        total=len(by_case),
        complete=sum(2 for v in pages.values() if set(v) == set(METRICS)),
        human_matched=len(by_case),
        pages=len(pages),
        file=sha256(SURVEYS),
        questions=sha256(QUESTIONS),
    )
    save_json(INDEX, info)
    print(info, flush=True)


def trials():
    info = load_json(INDEX)
    if info["version"] != TAG or info["file"] != sha256(SURVEYS):
        raise ValueError("Wordplay survey checksum mismatch")
    seen = set()
    counts = Counter()
    full = 0
    for row in read(SURVEYS):
        ids = [item["case"] for item in row["trials"]]
        if len(set(ids)) != 2 or row["group"] != uid(TAG, "page", ids) or seen.intersection(ids):
            raise ValueError("Unexpected page")
        seen.update(ids)
        full += 2 * int(set(row["surveys"]) == set(METRICS))
        for i, item in enumerate(row["trials"]):
            matches = item["same_as"]
            if len(matches) != len(NAMES) or any(
                j > k or j < 0 or matches[j] != j for k, j in enumerate(matches)
            ):
                raise ValueError("Bad equality map")
            grades = {}
            for d, batches in row["surveys"].items():
                _, size, legal = METRICS[d]
                if (
                    sum(map(len, batches)) != size
                    or not all(batches)
                    or any(
                        len(z) != 2 or len(z[i]) != len(NAMES) or any(x not in legal for x in z[i])
                        for b in batches
                        for z in b
                    )
                ):
                    raise ValueError("Changed ballot")
                counts[d] += 1
                grades[d] = [[z[i] for z in b] for b in batches]
            yield dict(**item, group=row["group"], ratings=grades)
    if (
        len(seen) != info["total"]
        or full != info["complete"]
        or any(counts[t] != 2 * info["surveys"][t]["forms"] for t in METRICS)
    ):
        raise ValueError("Missing questionnaire")


if __name__ == "__main__":
    collect()
