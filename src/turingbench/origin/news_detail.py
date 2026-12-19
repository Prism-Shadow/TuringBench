"""Separate historical news from title-conditioned reports without treating dates as fact labels."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import date

import numpy as np

from . import public_score, public_text, review_metrics
from .catalog import load_json, save_json, sha256
from .common import read, write

HOME = public_text.HOME
SUMMARY = public_text.REPORT / "markers.json"
MEASURED = HOME / "news-markers.jsonl.gz"
INFO = HOME / "news-markers.json"
VERSION = "news-strings-v1"
YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*年")
DATE = re.compile(r"(?<!\d)(202\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
MEDIA = re.compile(r"新浪|新华社|中新网|央视|本报|记者|通讯员|编者按")
FORMAT = re.compile(r"[xX某]{2}|\*{2}|语言模型|无法提供")
DRAWS = 2000
CLUES = ("year", "media", "format", "title")
NEW = set(range(2020, 2030))


def years(s):
    return {int(n) for n in YEAR.findall(s)}


def recent_day(s):
    for y, m, d in DATE.findall(s):
        try:
            date(int(y), int(m), int(d))
        except ValueError:
            continue
        return True
    return False


def observe(title, reference, article):
    stated = years(article)
    baseline = years(reference)
    original = baseline | years(title)
    return dict(
        year=bool(stated),
        media=bool(MEDIA.search(article)),
        format=bool(FORMAT.search(article)),
        title=public_text.norm(title) in public_text.norm(article),
        recent=bool(NEW & stated),
        novel=bool((NEW & stated) - original),
        dated=recent_day(article),
        earlier=bool(baseline & set(range(2005, 2012)) and not (original & NEW)),
    )


def prepare():
    titles = {int(r["id"]): r["news_title"] for r in public_text.news_files("human")}
    records = []
    for r in public_text.records("news", True):
        title = titles[r["source_id"]]
        items = {k: observe(title, r["texts"]["human"], v) for k, v in r["texts"].items()}
        records.append(dict(case=r["case"], flags=items))
    write(MEASURED, records)
    save_json(INFO, dict(version=VERSION, metadata=sha256(HOME / "news.json"), measurements=sha256(MEASURED)))


def join():
    if load_json(INFO) != dict(
        version=VERSION, metadata=sha256(HOME / "news.json"), measurements=sha256(MEASURED)
    ):
        raise ValueError("Publication checksum mismatch")
    markers = {r["case"]: r["flags"] for r in read(MEASURED)}
    for r in public_score.scored("news"):
        flags = markers.pop(r["case"])
        if (
            set(flags) != set(r["items"])
            or flags["human"]["novel"]
            or len({v["earlier"] for v in flags.values()}) != 1
            or any((v["dated"] or v["novel"]) and not v["recent"] for v in flags.values())
        ):
            raise ValueError("Markers not aligned with the news audit")
        yield dict(r, flags=flags)
    if markers:
        raise ValueError("Leftover markers")


def calendar(rows, key, draws):
    cols = ("recent", "novel", "dated", "recent_given_earlier")
    markers = [r["flags"][key] for r in rows]
    events = np.array([[v["recent"], v["novel"], v["dated"], v["earlier"] and v["recent"]] for v in markers])
    den = np.array([[1, 1, 1, int(v["earlier"])] for v in markers])
    groups = [r["group"] for r in rows]
    stats, _ = review_metrics.rates(groups, events, den, cols, draws)
    return dict(
        n=len(rows),
        groups=len(set(groups)),
        eligible=int(den[:, -1].sum()),
        counts={k: sum(int(v[k]) for v in markers) for k in (*cols[:3], *CLUES)},
        recent_given_earlier=int(events[:, -1].sum()),
        rates=stats,
    )


def screen(rows, m):
    others = ("human", m)
    clean = [r for r in rows if all(not any(r["flags"][k][v] for v in CLUES) for k in others)]
    prefix = [r for r in clean if all("prefix" in r["items"][k] for k in others)]
    same = [r for r in prefix if len({r["items"][k]["prefix"]["domain"] for k in others}) == 1]
    return (("unmarked", "native", clean), ("unmarked96", "prefix", prefix), ("same96", "prefix", same))


def assess(rows, m, view, draws):
    group = [r["group"] for r in rows for _ in range(2)]
    ordered = [r["items"][k][view] for r in rows for k in ("human", m)]
    scores, high, labels, _ = zip(*(v["results"]["review"] for v in ordered), strict=True)
    stats, _ = review_metrics.assess([0, 1] * len(rows), scores, group, np.asarray(high), labels, draws)
    return dict(
        pairs=len(rows),
        topics=dict(Counter(r["topic"] for r in rows)),
        human_routes=dict(Counter(x["domain"] for x in ordered[::2])),
        model_routes=dict(Counter(x["domain"] for x in ordered[1::2])),
        **stats,
    )


def summary(draws):
    rows = list(join())
    out = dict(inputs=sha256(INFO), draws=draws, human=calendar(rows, "human", draws), models={})
    for m in public_text.CHINESE:
        available = [r for r in rows if m in r["items"]]
        conditions = {
            k: assess(part, m, view, draws) if part else None for k, view, part in screen(available, m)
        }
        out["models"][m] = dict(
            human=calendar(available, "human", draws), model=calendar(available, m, draws), **conditions
        )
        print(m, [len(x[2]) for x in screen(available, m)], flush=True)
    save_json(SUMMARY, out)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "summary"))
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    else:
        with threadpool_limits(1):
            summary(DRAWS)
