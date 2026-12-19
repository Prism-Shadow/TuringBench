"""Additional paper abstracts. Verify the last pre-2022 version, compare generators by title.

Use only publicly labelled RAID training rows. Do not try to recover its blind test labels.
Newer RAID+ generators are always evaluation-only.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime

import pyarrow.parquet as pq

from .common import RAW, rng, row, summarize, write
from .samples_text import clean, eligible


def normalized(x):
    return re.sub(r"[\W_]+", "", x.casefold())


def source_rows():
    csv.field_size_limit(20_000_000)
    with (RAW / "raid.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["domain"] != "abstracts":
                break
            yield r


def originals(wanted):
    result, duplicates = {}, set()
    for path in sorted((RAW / "arxiv").glob("*.parquet")):
        source = path.relative_to(RAW).as_posix()
        targets, n = {}, 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=10240, columns=["title"]):
            found = [
                (i, k)
                for i, title in enumerate(batch[0].to_pylist(), n)
                if (k := normalized(title or "")) in wanted
            ]
            n += len(batch)
            if not found:
                continue
            targets.update(found)
        if not targets:
            continue
        fields = ["id", "title", "abstract", "authors_parsed", "versions"]
        n = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=fields):
            for ix in range(n, n + len(batch)):
                if ix not in targets:
                    continue
                data = batch.slice(ix - n, 1).to_pylist()[0]
                title, y = clean(data["title"]), clean(data["abstract"])
                author = data["authors_parsed"]
                if not author or not data["versions"] or not eligible(title, y):
                    continue
                date = max(parsedate_to_datetime(a["created"]).year for a in data["versions"])
                if date >= 2022 or not 150 <= len(y) <= 3000:
                    continue
                author_key = normalized(" ".join(author[0][:2]))
                key = targets[ix]
                if key in result:
                    duplicates.add(key)
                result[key] = (source, data["id"], date, title, y, author_key)
            n += len(batch)
    return {k: v for k, v in result.items() if k not in duplicates}


def collect():
    raid, source, extension = defaultdict(lambda: defaultdict(list)), {}, defaultdict(dict)
    for r in source_rows():
        if r["attack"] != "none":
            continue
        if r["model"] == "human":
            source[r["id"]] = normalized(r["title"])
            continue
        answer = clean(r["generation"])
        if len(answer) > 40:
            raid[r["source_id"]][r["model"]].append((r["id"], answer))
    fails = Counter()
    for r in pq.ParquetFile(RAW / "raidplus.parquet").read().to_pylist():
        if r["error"] or len(r["generation"] or "") <= 40:
            fails[r["new_model"]] += 1
            continue
        prompt = r["prompt"]
        if '"' not in prompt:
            continue
        key = normalized(prompt.split('"', 1)[1].rsplit('"', 1)[0])
        name = r["new_model"]
        if name not in extension[key] or r["prompt_id"] < extension[key][name][0]:
            extension[key][name] = (r["prompt_id"], clean(r["generation"]))
    known = set(source.values())
    corpus = originals(known | set(extension))
    print(
        "RAID",
        len(known),
        "RAID+",
        len(extension),
        "titles shared",
        len(known & set(extension)),
        "unique eligible matches",
        len(corpus),
        "invalid / too short",
        fails,
        flush=True,
    )
    tasks = []
    used, authors, perturb = set(), set(), {}
    for reference, title in sorted(source.items()):
        if title in used or title not in corpus:
            continue
        src, paper, date, ctx, human, author = corpus[title]
        choices = raid[reference]
        available = sorted(set(choices) - {"gpt4", "chatgpt"})
        if not available:
            continue
        rnd = rng("raid", title)
        primary = rnd.choice(available)
        ai_key, ai = rnd.choice(choices[primary])
        r = row(
            "abstract",
            src,
            paper,
            "paper:" + author,
            human,
            year=date,
            lang="en",
            context=ctx,
            model="raid-" + primary,
            ai=ai,
            ai_source="raid.csv",
            ai_locator=ai_key,
            task="abstract",
            variants={},
        )
        if r["split"] == "test":
            for model in ("gpt4", "chatgpt"):
                if model in choices:
                    r["variants"]["raid-" + model] = rnd.choice(choices[model])[1]
            for model, (_, value) in extension.get(title, {}).items():
                r["variants"]["plus-" + model] = value
            perturb[reference] = (r, "human")
            perturb[ai_key] = (r, "ai")
        tasks.append(r)
        used.add(title)
        authors.add(author)
    for title, gens in sorted(extension.items()):
        if title in known or title not in corpus:
            continue
        src, paper, date, ctx, human, author = corpus[title]
        if author in authors:
            continue
        primary = rng("raid-plus", title).choice(sorted(gens))
        ident, ai = gens[primary]
        tasks.append(
            row(
                "abstract",
                src,
                paper,
                "paper:" + author,
                human,
                year=date,
                lang="en",
                context=ctx,
                model="plus-" + primary,
                ai=ai,
                ai_source="raidplus.parquet",
                ai_locator=ident,
                task="abstract",
                split="external",
                variants={"plus-" + k: text for k, (_, text) in gens.items() if k != primary},
            )
        )
    for entry in source_rows():
        key = entry["adv_source_id"]
        if entry["attack"] not in ("paraphrase", "synonym") or key not in perturb:
            continue
        r, side = perturb[key]
        text = clean(entry["generation"])
        if text:
            r[entry["attack"] + "_" + side] = text
    summarize(tasks)
    print(
        "generators",
        Counter(r["model"] for r in tasks),
        "extra",
        Counter(k for r in tasks for k in r["variants"]),
    )
    write("work/abstracts.jsonl.gz", tasks)


if __name__ == "__main__":
    collect()
