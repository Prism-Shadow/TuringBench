"""Trace Chinese movie opinions to their old versions and pair opposing ratings within a film."""

from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write
from .samples_text import eligible

VERSION = "movie-opinions-1"
BASE = RAW / "cine-review"
DMSC = BASE / "DMSC-v2.zip"
WORK = Path("work/cine-review")
GENERATIONS = WORK / "generated"
HOME = DATA / "movie-opinions"
OUT = RESULTS / "movie-opinions"
DOMAIN = "personal-essay"
SAMPLE = WORK / "sample.jsonl.gz"
UNUSED = WORK / "blocked.jsonl.gz"
JOBS = WORK / "tasks.jsonl.gz"
META = HOME / "selection.json"
SCHEDULE = HOME / "pairs.jsonl.gz"
SOURCES = (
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
TEMPLATES = {
    "以第一人称": "personal",
    "描绘观看": "emotion",
    "请作为一名": "viewer",
    "为未看过": "guide",
    '为"': "setup",
    "为电影": "professional",
    "从技术角度": "technical",
    "评价": "implicit",
    "分析": "director",
    "解码": "symbol",
}
CAP = 20
MAX_DIFFERENCE = 12
MIN_HAN = 24
ARCHIVE_COUNT = 2_125_056


def csv_path(m):
    if m not in ("human", *SOURCES):
        raise ValueError("Unknown collection")
    return BASE / ("CReD_film_review_" + m + ".csv")


def legacy_key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def trim(text):
    return "".join(text.split())


def user(name):
    # Only used for local exclusion. Never include this value in a published row.
    return uid("local-dmsc-name", unicodedata.normalize("NFKC", name).strip().casefold())


def han(t):
    return "".join(re.findall(r"[\u3400-\u9fff]+", t))


def template(prompt):
    hits = [key for prefix, key in TEMPLATES.items() if prompt.startswith(prefix)]
    if len(hits) != 1:
        raise ValueError("Unrecognized prompt")
    return hits[0]


def sourced(m, human=None):
    out = {}
    with csv_path(m).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            original = r["attribution"] == "human"
            if r["attribution"] != m or int(r["label"]) != int(original):
                raise ValueError("Changed source label")
            k = r["id"] if original else r["original_id"]
            if not k or k in out or not r["film_title"]:
                raise ValueError("Duplicate or missing question")
            if not original:
                if human[k]["film_title"] != r["film_title"] or r["film_title"] not in r["prompt"]:
                    raise ValueError("Unmatched film")
                r["condition"] = template(r["prompt"])
            out[k] = r
    return out


def archive():
    """Read rows without extracting any usernames, links or comments to a public path."""
    with (
        zipfile.ZipFile(DMSC) as z,
        z.open("DMSC.csv") as b,
        io.TextIOWrapper(b, encoding="utf-8-sig", newline="") as src,
    ):
        data = csv.reader(src)
        if next(
            data
        ) != "ID,Movie_Name_EN,Movie_Name_CN,Crawl_Date,Number,Username,Date,Star,Comment,Like".split(","):
            raise ValueError("Unknown archival columns")
        i = 0
        for i, x in enumerate(data, 1):
            if len(x) != 10:
                raise ValueError("Changed historical record format")
            yield x[2], x[5], x[6], x[3], x[7], x[8]
        if i != ARCHIVE_COUNT:
            raise ValueError("Wrong historical archive size")


def dated(when, collected):
    try:
        return date.fromisoformat(when) <= date.fromisoformat(collected) < date(2022, 1, 1)
    except ValueError:
        return False


def retain(candidates):
    """One conservative decision per historical review. Keep simultaneous exact and loose matches separate."""
    states = Counter()
    keep = []
    seen = set()
    for item in sorted(candidates, key=lambda r: r["case"]):
        records = item["hits"]
        if not records:
            reason = "missing"
        elif len(records) != 1:
            reason = "many"
        else:
            name, owner, when, retrieved, stars, original = records[0]
            if name != item["title"]:
                reason = "film"
            elif trim(item["text"]) != trim(original):
                reason = "different"
            elif not dated(when, retrieved):
                reason = "dates"
            elif not owner.strip() or stars not in ("1", "2", "3", "4", "5"):
                reason = "missing_metadata"
            elif not eligible(original) or len(han(original)) < MIN_HAN:
                reason = "content"
            elif user(owner) in seen:
                reason = "duplicate_user"
            else:
                seen.add(user(owner))
                reason = "included"
                keep.append(
                    dict(
                        case=item["case"],
                        original=item["original"],
                        title=name,
                        group=uid("cine-film", name),
                        year=int(when[:4]),
                        collected=int(retrieved[:4]),
                        stars=int(stars),
                        length=len(trim(original)),
                        text=original,
                    )
                )
        states[reason] += 1
    return keep, dict(states)


def aligned(human):
    all_ids = {legacy_key(z["text"]): i for i, z in human.items()}
    if len(all_ids) != len(human) or "" in all_ids:
        raise ValueError("No unique key for the requested historical controls")
    bykey = defaultdict(list)
    for record in archive():
        key = legacy_key(record[-1])
        if key in all_ids:
            bykey[key].append(record)
    blocked = {user(t[1]) for v in bykey.values() for t in v}
    write(UNUSED, (dict(local_name=k) for k in sorted(blocked)))
    candidates = []
    for key, i in all_ids.items():
        candidates.append(
            dict(
                case=uid(VERSION, "case", i),
                original=i,
                title=human[i]["film_title"],
                text=human[i]["text"],
                hits=bykey[key],
            )
        )
    return retain(candidates)


def pair_opinions(sample):
    per = defaultdict(list)
    for x in sample:
        per[x["group"]].append(x)
    if len({x["case"] for x in sample}) != len(sample):
        raise ValueError("Duplicate reviews")
    for g, items in sorted(per.items()):
        candidates = []
        for a in items:
            if a["stars"] not in (1, 2):
                continue
            for b in items:
                if b["stars"] not in (4, 5):
                    continue
                diff = abs(a["length"] - b["length"])
                if diff <= MAX_DIFFERENCE:
                    candidates.append((diff, uid(VERSION, "contrast", a["case"], b["case"]), a, b))
        taken = set()
        for diff, k, a, b in sorted(candidates):
            if len(taken) >= 2 * CAP:
                break
            if a["case"] in taken or b["case"] in taken:
                continue
            taken.update((a["case"], b["case"]))
            yield dict(
                pair=k,
                group=g,
                low=a["case"],
                high=b["case"],
                target=round((a["length"] + b["length"]) / 2),
                difference=diff,
            )


def task(p, source):
    if source["case"] not in (p["low"], p["high"]) or p["group"] != source["group"]:
        raise ValueError("Mispaired review")
    msg = (
        f"请写一条第一人称中文观影短评。电影是《{source['title']}》，"
        f"你的评价是五星中的{source['stars']}星。篇幅约{p['target']}字。"
        "请直接写短评，不要说出片名、星级或分数。"
    )
    return dict(
        task="movie",
        case=source["case"],
        domain=DOMAIN,
        source="dmsc",
        sample_seed=p["pair"],
        max_tokens=256,
        instruction=msg,
    )


def prepare():
    human = sourced("human")
    titles = {q["film_title"] for q in human.values()}
    if len(human) != 2960 or len(titles) != 28:
        raise ValueError("Wrong edition of C-ReD")
    editions = {}
    for m in SOURCES:
        versions = sourced(m, human)
        editions[m] = dict(rows=len(versions), prompts=Counter(v["condition"] for v in versions.values()))
    selected, filtering = aligned(human)
    write(SAMPLE, selected)
    items = {q["case"]: q for q in selected}
    pairs = list(pair_opinions(selected))
    write(SCHEDULE, pairs)
    write(JOBS, (task(p, items[p[k]]) for p in pairs for k in ("low", "high")))
    films = {q: uid("cine-film", q) for q in sorted(titles)}
    info = dict(
        version=VERSION,
        archive_rows=ARCHIVE_COUNT,
        candidates=len(human),
        editions=editions,
        archives={f.name: sha256(f) for f in [DMSC, *(csv_path(m) for m in ("human", *SOURCES))]},
        selection=filtering,
        stars=Counter(x["stars"] for x in selected),
        years=Counter(x["year"] for x in selected),
        collection=Counter(x["collected"] for x in selected),
        matched=len(pairs),
        films={
            g: dict(
                controls=sum(q["group"] == g for q in selected), contrasts=sum(q["group"] == g for q in pairs)
            )
            for g in films.values()
        },
        pairs=sha256(SCHEDULE),
        tasks=sha256(JOBS),
        sample=sha256(SAMPLE),
        exclusion=sha256(UNUSED),
    )
    save_json(META, info)
    print(
        "selection",
        filtering,
        "controlled",
        len(pairs),
        "movies",
        len(set(t["group"] for t in pairs)),
        flush=True,
    )


def ready():
    meta = load_json(META)
    if meta["version"] != VERSION or any(
        meta[k] != sha256(p)
        for k, p in (("sample", SAMPLE), ("tasks", JOBS), ("exclusion", UNUSED), ("pairs", SCHEDULE))
    ):
        raise ValueError("Stale review selection")
    return meta


def jobs():
    ready()
    items = {r["case"]: r for r in read(SAMPLE)}
    expected = [task(p, items[p[k]]) for p in read(SCHEDULE) for k in ("low", "high")]
    if list(read(JOBS)) != expected:
        raise ValueError("Changed review generation prompts")
    yield from expected


if __name__ == "__main__":
    prepare()
