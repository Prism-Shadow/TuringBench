"""Re-join C-ReD and OpAI-Bench to historical source collections. No raw content in the release."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write
from .samples_text import clean, eligible
from .writing import TOKEN

HOME = DATA / "public-audit"
REPORT = RESULTS / "public-audit"
WORK = Path("work/public-audit")
CATEGORIES = {
    "体育": "sports",
    "时政": "public",
    "财经": "finance",
    "娱乐": "entertainment",
    "教育": "education",
}
CHINESE = (
    "claude-3.5-haiku",
    "deepseek-r1",
    "deepseek-v3",
    "doubao-1.5-pro",
    "gemini-2.5-flash",
    "gpt-3.5-turbo",
    "gpt-4o",
    "qwen-2.5",
    "qwen-3",
)
ENGLISH = ("gemini-2.5-flash", "gpt-5.4", "gpt-5.4-nano", "qwen3-8b")
STAGES = ("none", "polish", "paraphrase", "style", "compress", "expand", "style", "paraphrase", "polish")
NUMBER = re.compile(r"\d+(?:\.\d+)?[%％]?")
YEAR = re.compile(r"(?:19|20)\d{2}(?=年)")
PREFIX = 96
UNITS = ("news", "edits")


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def prior():
    abstracts = set()
    seen = set()
    for study in ("text", "qa", "abstracts"):
        for r in read(f"work/{study}.jsonl.gz"):
            if study == "abstracts":
                abstracts.add(r["group"])
            for s in (r["human"], r["ai"], *r.get("variants", {}).values()):
                if isinstance(s, str):
                    seen.add(uid("passage", norm(s)))
    return seen, abstracts


def near_groups(records):
    """Connect passages with at least 70% shared unique 12-grams relative to the smaller set."""
    groups = {k: k for k in records}

    def root(k):
        while groups[k] != k:
            groups[k] = groups[groups[k]]
            k = groups[k]
        return k

    bins = defaultdict(list)
    sizes = {}
    edges = 0
    for k in sorted(records):
        s = norm(records[k]["text"])
        grams = {s[i : i + 12] for i in range(len(s) - 11)}
        if not grams:
            raise ValueError("Missing article")
        sizes[k] = len(grams)
        overlap = Counter()
        for gram in grams:
            overlap.update(bins[gram])
            bins[gram].append(k)
        for j, n in sorted(overlap.items()):
            if n >= 0.70 * min(sizes[k], sizes[j]):
                a, b = root(k), root(j)
                groups[max(a, b)] = min(a, b)
                edges += 1
    return {k: uid("C-ReD", root(k)) for k in groups}, edges


def number_checks(title, text):
    def values(s):
        return {v.replace("％", "%") for v in NUMBER.findall(s)}

    stated = values(title)
    retained = stated & values(text)
    new = {v for v in YEAR.findall(text) if v not in title}
    return dict(title=len(stated), retained=len(retained), new_years=len(new), units=len(TOKEN.findall(text)))


def news_files(model):
    with (RAW / "cred" / f"CReD_news_{model}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["label"] != str(int(model == "human"))
                or row["attribution"] != model
                or row["news_category"] not in CATEGORIES
            ):
                raise ValueError("Unexpected C-ReD annotation")
            yield row


def historical(records):
    targets = {(r["news_category"], norm(r["news_title"])): r for r in records.values()}
    if len(targets) != 3000:
        raise ValueError("Unexpected news titles")
    hits = defaultdict(list)
    counts = Counter()
    for topic, name in CATEGORIES.items():
        with (RAW / "thuc" / (name + ".jsonl")).open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                v = json.loads(line)
                r = targets.get((topic, norm(v["title"])))
                if r is None:
                    continue
                counts[r["id"]] += 1
                if norm(r["text"]) and norm(r["text"]) in norm(v["content"]):
                    hits[r["id"]].append(i)
    return hits, dict(Counter(counts.values()))


def news():
    prior_text, _ = prior()
    src = {r["id"]: r for r in news_files("human")}
    hits, title_counts = historical(src)
    verified = len(hits)
    seen = set()
    rejection = Counter()
    retained = {}
    for k, r in sorted(src.items()):
        answer = clean(r["text"])
        key = uid("passage", norm(answer))
        if k not in hits:
            rejection["source"] += 1
        elif not eligible(answer, clean(r["news_title"])) or len(norm(answer)) < 12:
            rejection["screen"] += 1
        elif key in prior_text or key in seen:
            rejection["duplicate"] += 1
        else:
            seen.add(key)
            retained[k] = r
    groups, edges = near_groups(retained)
    cases = defaultdict(dict)
    stats = {}
    for name in CHINESE:
        present = set()
        removed = Counter()
        for r in news_files(name):
            k = r["original_id"]
            h = src[k]
            if (
                k in present
                or h["news_title"] != r["news_title"]
                or h["news_category"] != r["news_category"]
                or r["news_title"] not in r["prompt"]
            ):
                raise ValueError("Unmatched news request")
            present.add(k)
            answer = clean(r["text"])
            if k not in retained:
                removed["human"] += 1
            elif not answer or not eligible(answer):
                removed["screen"] += 1
            elif uid("passage", norm(answer)) in prior_text:
                removed["prior"] += 1
            else:
                cases[k][name] = answer
        stats[name] = dict(
            available=len(present),
            missing=len(src) - len(present),
            removed=dict(removed),
            included=len(present) - sum(removed.values()),
        )
    for k, h in retained.items():
        cases[k]["human"] = clean(h["text"])
    out = []
    for k, answers in sorted(cases.items()):
        topic = src[k]["news_category"]
        title = clean(src[k]["news_title"])
        out.append(
            dict(
                case=uid("news-audit", k),
                group=groups[k],
                topic=CATEGORIES[topic],
                source_id=int(k),
                index=min(hits[k]),
                last_year=2011,
                checks={m: number_checks(title, t) for m, t in answers.items()},
                texts=answers,
            )
        )
    return out, dict(
        candidates=len(src),
        matched=verified,
        title_matches=title_counts,
        rejected=dict(rejection),
        complete=sum(len(v) == len(CHINESE) + 1 for v in cases.values()),
        edges=edges,
        generators=stats,
    )


def edit_flags(r):
    spans = json.loads(r["ai_spans_char"])
    text = r["text"]
    end = 0
    mark = bytearray(len(text))
    for a, b in spans:
        if not end <= a < b <= len(text):
            raise ValueError("Invalid edited range")
        mark[a:b] = b"\x01" * (b - a)
        end = b
    if not math.isclose(sum(mark) / len(mark), r["ai_char_ratio"], abs_tol=1e-10):
        raise ValueError("Edited share does not match labels")
    return [int(v) for c, v in zip(text, mark, strict=True) if c.isalnum()]


def alnum(s):
    return "".join(c for c in s if c.isalnum())


def positions(r, tok):
    from . import segments

    flags = edit_flags(r)
    raw = r["text"]
    t = clean(raw)
    normalized = segments.normalize(t)
    if alnum(raw) != alnum(normalized):
        return None
    problem = segments.segment(t, tok)
    visible = "".join(problem["parts"])
    if not normalized.startswith(visible):
        raise ValueError("Reader prefix mismatch")
    used = 0
    x = []
    for part in problem["parts"]:
        n = len(alnum(part))
        if not n:
            return None
        x.append([n, sum(flags[used : used + n])])
        used += n
    if not problem["clipped"] and used != len(flags):
        raise ValueError("Incorrect span coverage")
    return x


def trajectories():
    import pyarrow.parquet as pq

    titles = {}
    versions = defaultdict(dict)
    fields = "id document_hash_id split domain generator subset edit_operation version version_index text ai_spans_char ai_char_ratio".split()
    for model in ENGLISH:
        for r in pq.read_table(
            RAW / "opai" / ("abstracts_" + model + ".parquet"), columns=fields
        ).to_pylist():
            idx = r["version_index"]
            if (
                r["generator"] != model
                or r["subset"] != "main"
                or r["split"] != "test"
                or r["domain"] != "abstracts"
                or r["version"] != f"v{idx}"
                or not 0 <= idx < len(STAGES)
                or r["edit_operation"] != STAGES[idx]
            ):
                raise ValueError("Unexpected history")
            k = norm(r["id"])
            if (
                titles.setdefault(k, r["document_hash_id"]) != r["document_hash_id"]
                or idx in versions[k, model]
            ):
                raise ValueError("Duplicate version")
            versions[k, model][idx] = r
    return titles, versions


def edits():
    from .abstracts import originals
    from .fragments import tokenizer

    titles, versions = trajectories()
    prior_text, prior_authors = prior()
    tok = tokenizer()
    sources = originals(titles)
    print("archived", len(sources), "of", len(titles), flush=True)
    by_paper = defaultdict(set)
    out = []
    rejected = Counter()
    kind = defaultdict(Counter)
    for (title, model), seq in sorted(versions.items()):
        if set(seq) != set(range(len(STAGES))):
            status = "incomplete"
        elif title not in sources:
            status = "no_historical_match"
        elif sources[title][4] != clean(seq[0]["text"]):
            status = "wrong_abstract"
        else:
            src, paper, year, _, text, author = sources[title]
            group = uid("group", "paper:" + author)
            by_paper[title].add(model)
            if not author or group in prior_authors or uid("passage", norm(text)) in prior_text:
                status = "prior"
            elif any(not eligible(clean(r["text"])) or not norm(r["text"]) for r in seq.values()):
                status = "screen"
            else:
                answer = {}
                checks = {}
                for i, r in sorted(seq.items()):
                    if not i and r["ai_char_ratio"] != 0:
                        raise ValueError("Unexpected edits in seed")
                    key = f"v{i}"
                    answer[key] = clean(r["text"])
                    checks[key] = dict(fraction=r["ai_char_ratio"], positions=positions(r, tok))
                out.append(
                    dict(
                        case=uid("opai", paper, model),
                        group=group,
                        model=model,
                        paper=uid("arxiv-seed", paper),
                        year=year,
                        source=src,
                        document=titles[title],
                        texts=answer,
                        checks=checks,
                    )
                )
                status = "kept"
        kind[model][status] += 1
        if status != "kept":
            rejected[status] += 1
    return out, dict(
        candidates=len(titles),
        trajectories=len(versions),
        historical_titles=len(sources),
        matched=len(by_paper),
        kept_papers=len({r["paper"] for r in out}),
        rejected=dict(rejected),
        generators={m: dict(counts) for m, counts in kind.items()},
        unaligned=sum(v["positions"] is None for r in out for v in r["checks"].values()),
    )


def collect(name):
    out, info = {"news": news, "edits": edits}[name]()
    out.sort(key=lambda r: r["case"])
    public = HOME / f"{name}.jsonl.gz"
    private = WORK / f"{name}.jsonl.gz"
    write(private, out)
    write(public, ({k: v for k, v in r.items() if k != "texts"} for r in out))
    stats = dict(
        info,
        groups=len({r["group"] for r in out}),
        cases=len(out),
        readings=sum(len(r["texts"]) for r in out),
        sha256=sha256(public),
        archive=sha256(private),
    )
    save_json(HOME / (name + ".json"), stats)
    print(name, stats, flush=True)


def records(name, private=False):
    meta = load_json(HOME / (name + ".json"))
    src = (WORK if private else HOME) / (name + ".jsonl.gz")
    if sha256(src) != meta["archive" if private else "sha256"]:
        raise ValueError("Unmatched external study")
    data = list(read(src))
    if not len(data) == len({r["case"] for r in data}) == meta["cases"] or meta["groups"] != len(
        {r["group"] for r in data}
    ):
        raise ValueError("Changed external groups")
    if meta["readings"] != sum(len(r["checks"]) for r in data):
        raise ValueError("Changed external labels")
    for r in data:
        if private != ("texts" in r) or private and r["texts"].keys() != r["checks"].keys():
            raise ValueError("Unexpected publication fields")
        if name == "news":
            if (
                "human" not in r["checks"]
                or set(r["checks"]) - set(CHINESE) - {"human"}
                or r["last_year"] != 2011
                or r["topic"] not in CATEGORIES.values()
            ):
                raise ValueError("Wrong news source")
        elif (
            set(r["checks"]) != {f"v{i}" for i in range(len(STAGES))}
            or r["year"] >= 2022
            or r["model"] not in ENGLISH
        ):
            raise ValueError("Wrong edit sequence")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=UNITS)
    collect(parser.parse_args().source)
