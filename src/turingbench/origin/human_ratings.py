"""Independent expert-translation annotations and reader ratings of archived narratives."""

from __future__ import annotations

import argparse
import csv
import re
import tarfile
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import DATA, RESULTS, save_json, vector
from .common import RAW, read, uid, write
from .metrics import adjust_bh, paired
from .writing import TOKEN, features, prefix

STORY = "hanna"
STORIES = ["Relevance", "Coherence", "Empathy", "Surprise", "Engagement", "Complexity"]
TRANSLATION = [
    "major",
    "mistranslation",
    "omission",
    "addition",
    "grammar",
    "terminology",
    "awkward",
    "weighted",
]
SETS = [f"mqm_newstest{year}_{pair}" for year in (2020, 2021) for pair in ("ende", "zhen")]
HOME = DATA / "ratings"


def normalize(s):
    return re.sub("[^a-z0-9]", "", s.lower().replace("<newline>", "").replace("<unk>", ""))


def match_human(answers):
    """Use source + target together. Original full edition or an unbroken leading excerpt."""
    wanted = defaultdict(list)
    for prompt, answer in answers.items():
        text = normalize(answer)
        if len(text) < 350:
            raise ValueError("Insufficient historical evidence")
        wanted[text[:80]].append((normalize(prompt), text, prompt))
    results = defaultdict(list)
    with tarfile.open(RAW / "wp.tar.gz", mode="r|gz") as wp:
        for member in wp:
            if member.name == "writingPrompts/test.wp_source":
                prompts = [normalize(t.decode()) for t in wp.extractfile(member)]
            if member.name == "writingPrompts/test.wp_target":
                for i, (question, raw) in enumerate(zip(prompts, wp.extractfile(member), strict=True)):
                    answer = normalize(raw.decode())
                    for query, target, original in wanted.get(answer[:80], []):
                        if question.endswith(query) and answer.startswith(target):
                            results[original].append((i, "full" if answer == target else "prefix"))
                break
    return {q: v[0] for q, v in results.items() if len(v) == 1}


def stories():
    path = RAW / "review/hanna_stories_annotations.csv"
    with path.open(encoding="utf-8", newline="") as f:
        lines = list(csv.DictReader(f))
    humans = {r["Prompt"]: r["Human"] for r in lines}
    verified = match_human(humans)
    grouped = defaultdict(lambda: defaultdict(list))
    for r in lines:
        q, m = r["Prompt"], r["Model"]
        if q not in verified:
            continue
        if humans[q] != r["Human"] or (m == "Human" and r["Story"] != humans[q]):
            raise ValueError("Inconsistent human control")
        grouped[q][m].append(r)
    out = []
    cols = sorted(features("demo"))
    workers = set()
    for q, systems in grouped.items():
        index, kind = verified[q]
        key = uid("wp-test", index)
        if len(systems) != 11 or "Human" not in systems:
            raise ValueError("Incomplete set of stories")
        item = dict(
            case=key, group=key, source_row=index, year=2018, verified=kind, ratings={}, x={}, equal={}
        )
        # All systems share the same prefix budget for this sensitivity analysis.
        n = min(48, min(len(TOKEN.findall(s[0]["Story"])) for s in systems.values()))
        for m, reviews in systems.items():
            readers = {v["Worker ID"] for v in reviews}
            workers.update(readers)
            texts = {v["Story"] for v in reviews}
            if len(reviews) != 3 or len(readers) != 3 or len(texts) != 1:
                raise ValueError("Unexpected story or rater multiplicity")
            values = [[int(r[k]) for k in STORIES] for r in reviews]
            if not all(1 <= s <= 5 for v in values for s in v):
                raise ValueError("Rating outside scale")
            text = texts.pop()
            item["ratings"][m] = sorted(values)
            item["x"][m] = vector(cols, features(text))
            if n:
                item["equal"][m] = vector(cols, features(prefix(text, n)))
        out.append(item)
    print(STORY, len(humans), len(out), Counter(v["verified"] for v in out), flush=True)
    write(HOME / (STORY + ".jsonl.gz"), out)
    return dict(
        prompts=len(humans),
        matched=len(out),
        excluded=len(humans) - len(out),
        readers=len(workers),
        stories=len(out) * 11,
        judgments=len(out) * 33,
        match=dict(Counter(v["verified"] for v in out)),
        features=cols,
        criteria=STORIES,
    )


def mqm(t):
    """A unit here is one rater's annotation of one segment from one submission."""
    out = np.zeros(len(TRANSLATION))
    for label, severity in t:
        if severity not in {"Major", "Minor"} or label == "Source error":
            continue
        major = severity == "Major"
        out[0] = max(out[0], int(major))
        keys = [
            "Accuracy/Mistranslation",
            "Accuracy/Omission",
            "Accuracy/Addition",
            "Fluency/Grammar",
            "Terminology",
            "Style/Awkward",
        ]
        for j, key in enumerate(keys, 1):
            if label == key or label.startswith(key + "/"):
                out[j] = 1
        out[-1] += (
            25
            if label.startswith("Non-translation")
            else 5
            if major
            else 0.1
            if label == "Fluency/Punctuation"
            else 1
        )
    return out


def translations(name):
    path = RAW / "review" / (name + ".tsv")
    year = int(name[12:16])
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if None in r or r["severity"] not in ("Major", "Minor", "no-error", "No-error", "Neutral"):
                raise ValueError("Malformed MQM data")
            grouped[r["doc"], r["seg_id"], r["system"], r["rater"]].append((r["category"], r["severity"]))
    records = defaultdict(lambda: defaultdict(list))
    for (doc, seg, system, _), labels in grouped.items():
        records[doc, seg][system].append(mqm(labels).tolist())
    counts = Counter()
    out = []
    for (doc, seg), systems in records.items():
        counts.update(len(v) for v in systems.values())
        refs = sorted(s for s in systems if is_human(s))
        ai = sorted(s for s in systems if not is_human(s) and "metricsystem" not in s)
        if not refs or not ai:
            continue
        out.append(
            dict(
                case=uid(name, doc, seg),
                group=uid(name, doc),
                year=year,
                ratings={k: sorted(v) for k, v in systems.items()},
            )
        )
    total = len(out)
    print(name, year, total, counts, flush=True)
    if not total or year not in (2020, 2021):
        raise ValueError("Check year or exclusions")
    write(HOME / (name + ".jsonl.gz"), out)
    return dict(
        segments=len(records),
        included=len(out),
        excluded=len(records) - total,
        criteria=TRANSLATION,
        rater_counts=dict(counts),
        judgments=len(grouped),
    )


def is_human(system):
    return system == "Human" or system.startswith(("Human-", "ref."))


def agreement(ratings):
    """Pairwise absolute disagreement and interval-scale alpha for fixed-size assignments."""
    n = np.array(ratings, dtype=float)
    if n.shape[1] < 2:
        return {}
    diffs = np.stack([n[:, i] - n[:, j] for i, j in combinations(range(n.shape[1]), 2)])
    expected = 2 * np.var(n, axis=(0, 1), ddof=1)
    return dict(
        same=(diffs == 0).mean(axis=(0, 1)).tolist(),
        mad=abs(diffs).mean(axis=(0, 1)).tolist(),
        alpha=[float(1 - a / b) if b > 0 else None for a, b in zip((diffs**2).mean(axis=(0, 1)), expected)],
    )


def evaluate(name, rows, criteria):
    groups = []
    human = []
    ai = []
    all_ai = []
    conditional = defaultdict(list)
    reviews = []
    counts = []
    for r in rows:
        means = {k: np.mean(v, axis=0) for k, v in r["ratings"].items()}
        ref = [v for k, v in means.items() if is_human(k)]
        machine = [v for k, v in means.items() if not is_human(k)]
        core = [v for k, v in means.items() if not is_human(k) and "metricsystem" not in k]
        groups.append(r["group"])
        human.append(np.mean(ref, axis=0))
        ai.append(np.mean(core, axis=0))
        all_ai.append(np.mean(machine, axis=0))
        counts.append([len(ref), len(core)])
        for k, v in means.items():
            conditional[k].append(v)
            reviews.append(r["ratings"][k])
    h, a = np.asarray(human), np.asarray(ai)
    stats = []
    for j, k in enumerate(criteria):
        metric = paired(groups, h[:, j], a[:, j], ("human-review", name, k), draws=5000)
        stats.append(dict(dataset=name, measure=k, all_systems=float(np.mean(all_ai, axis=0)[j]), **metric))
    systems = {
        k: dict(n=len(v), scores=np.mean(v, axis=0).tolist(), reference=is_human(k))
        for k, v in sorted(conditional.items())
    }
    return stats, dict(
        criteria=criteria,
        systems=systems,
        min_counts=np.min(counts, axis=0).tolist(),
        max_counts=np.max(counts, axis=0).tolist(),
        agreement=agreement(reviews),
    )


def extract():
    info = {STORY: stories()}
    for name in SETS:
        info[name] = translations(name)
    save_json(HOME / "schema.json", info)


def report():
    out = []
    detail = {}
    for name in [STORY, *SETS]:
        rows = list(read(HOME / (name + ".jsonl.gz")))
        stats, detail[name] = evaluate(name, rows, STORIES if name == STORY else TRANSLATION)
        out.extend(stats)
    adjust_bh(out)
    path = RESULTS / "human-ratings.json"
    save_json(path, dict(tests=out, details=detail))
    print(path, len(out), "tests", sum(r["q"] < 0.05 for r in out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summarize-only", action="store_true")
    opt = p.parse_args()
    with threadpool_limits(1):
        if not opt.summarize_only:
            extract()
        report()
