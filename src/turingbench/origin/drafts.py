"""Two verifiably dated arXiv submissions per paper, joined to independent early snapshots."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from zipfile import ZipFile

from . import public_text, writing
from .catalog import DATA, load_json, save_json, sha256
from .common import RAW, RELEASE, read, uid, write
from .samples_text import clean, eligible

HOME = DATA / "drafts"
WORK = Path("work/drafts")
PRIVATE = WORK / "drafts.jsonl.gz"
GENERATIONS = WORK / "answers"
SELECTION = HOME / "selection.json"
PAPERS = HOME / "subjects.jsonl.gz"
VERSION = "historical-revisions-v1"
YEARS = (2018, 2019)
ARCHIVES = ((2019, 2018), (2020, 2018), (2020, 2019))
CONTROL = 128
MAIN = 1000
REQUEST = 400
D = "abstract"
ALLOWED = {
    "cs.CL",
    "cs.CV",
    "cs.LG",
    "stat.ME",
    "stat.ML",
    "physics.optics",
    "physics.ed-ph",
    "math.AP",
    "math.CA",
    "math.DG",
    "math.SP",
    "math.PR",
    "math.FA",
    "math.GT",
}
PROMPT = (
    "Revise the following scientific abstract for clarity and flow. Preserve its technical content, "
    "claims and numerical values. Keep approximately the original length. "
    "Return only the revised abstract without a heading or explanation.\n\n"
)


def archive(snap, year):
    if (snap, year) not in ARCHIVES:
        raise ValueError("No such snapshot")
    return f"revisions/{snap}-{year}.tsv.zip"


def hashes():
    files = {archive(*pair) for pair in ARCHIVES}
    return {
        r["name"]: r["sha256"]
        for r in read(RELEASE / "sources" / "files.jsonl.gz")
        if r["name"] in files or r["name"].startswith("arxiv/")
    }


def identifier(value):
    """Undo decimal export of a modern YYMM.nnnnn id, allowing only sub-nanounit noise."""
    if not re.fullmatch(r"(?:18|19)(?:0[1-9]|1[0-2])\.\d+", value):
        raise ValueError("Unexpected contemporary paper identifier")
    z = Decimal(value)
    v = z.quantize(Decimal("0.00001"))
    if abs(z - v) > Decimal("1e-10") or v == int(v):
        raise ValueError("Not a recoverable five-digit paper number")
    return format(v, "f")


def table(snap, year, wanted=None):
    num = 0
    rows = {}
    member = f"processed_data/{snap}0101/per_year/{year}.tsv"
    with ZipFile(RAW / archive(snap, year)) as z, z.open(member) as f:
        for i, r in enumerate(
            csv.DictReader(io.TextIOWrapper(f, encoding="utf8", newline=""), delimiter="\t")
        ):
            key = identifier(r["arxiv_id"])
            num += 1
            if wanted is not None and key not in wanted:
                continue
            if key in rows or None in r:
                raise ValueError("Invalid early archive or duplicated paper id")
            topic = r["primary_cat"]
            if wanted is None and (topic not in ALLOWED and not topic.startswith(("astro-ph.", "cond-mat."))):
                continue
            rows[key] = (i, topic, r["created"], r["updated"], clean(r["title"]), clean(r["abstract"]))
    return num, rows


def current(early):
    import pyarrow.parquet as pq

    wanted = set(early)
    for path in sorted((RAW / "arxiv").glob("*.parquet")):
        f = pq.ParquetFile(path)
        n = 0
        positions = set()
        for batch in f.iter_batches(batch_size=65536, columns=["id"]):
            positions.update(i for i, key in enumerate(batch[0].to_pylist(), n) if key in wanted)
            n += len(batch)
        if not positions:
            continue
        n = 0
        for batch in f.iter_batches(
            batch_size=4096, columns=["id", "versions", "title", "abstract", "authors_parsed"]
        ):
            for i in range(n, n + len(batch)):
                if i in positions:
                    r = batch.slice(i - n, 1).to_pylist()[0]
                    wanted.remove(r["id"])
                    yield path.relative_to(RAW).as_posix(), i, r
            n += len(batch)


def previous():
    texts, groups = public_text.prior()
    papers = {uid("arxiv-seed", r["locator"]) for r in read("work/abstracts.jsonl.gz")}
    for r in public_text.records("edits", True):
        groups.add(r["group"])
        papers.add(r["paper"])
        texts.update(uid("passage", public_text.norm(t)) for t in r["texts"].values())
    return texts, groups, papers


def admissible(t):
    return (
        60 <= len(writing.TOKEN.findall(t)) <= 220
        and len(t) <= 2200
        and len(re.findall("[a-zA-Z]", t)) > len(t) * 0.55
        and eligible(t)
    )


def timestamps(v, year):
    if not v or [r["version"] for r in v] != ["v1", "v2"]:
        return None
    a, b = (parsedate_to_datetime(r["created"]).date() for r in v)
    if (
        a.year != year
        or not date(year + 1, 2, 1) <= b < date(2022, 1, 1)
        or date(2019, 12, 1) <= b < date(2020, 2, 1)
    ):
        return None
    return a.isoformat(), b.isoformat()


def candidates(year, prior):
    n, early = table(year + 1, year)
    mid = table(2020, 2018, set(early))[1] if year == 2018 else {}
    seen_text, seen_authors, seen_papers = prior
    counts = Counter(total=n, domain=len(early))
    rows = []
    for file, position, v in current(early):
        key = v["id"]
        counts["linked"] += 1
        when = timestamps(v["versions"], year)
        if when is None:
            continue
        counts["versions"] += 1
        i, field, created, updated, old_title, first = early[key]
        start, end = when
        if start != created or updated not in ("", created):
            continue
        counts["dated"] += 1
        title = clean(v["title"] or "")
        last = clean(v["abstract"] or "")
        if not title or public_text.norm(old_title) != public_text.norm(title):
            continue
        counts["title"] += 1
        middle = None
        if year == 2018:
            if key not in mid:
                continue
            middle, _, a, b, m_t, m_text = mid[key]
            expect = (end, last) if end[:4] == "2019" else (start, first)
            if (
                a != start
                or (b or a) != expect[0]
                or public_text.norm(m_text) != public_text.norm(expect[1])
                or public_text.norm(m_t) != public_text.norm(title)
            ):
                continue
        counts["confirmed"] += 1
        if (
            not v["authors_parsed"]
            or not eligible(title)
            or not all(admissible(text) for text in (first, last))
        ):
            continue
        name = public_text.norm(" ".join(v["authors_parsed"][0][:2]))
        group = uid("group", "paper:" + name)
        paper = uid("arxiv-seed", key)
        known = [uid("passage", public_text.norm(t)) for t in (first, last)]
        if not name or group in seen_authors or paper in seen_papers or seen_text.intersection(known):
            continue
        same = first == last
        if not same and (known[0] == known[1] or tokens(first) == tokens(last)):
            continue
        counts["stable" if same else "revision"] += 1
        rows.append(
            dict(
                paper=paper,
                case=uid(VERSION, paper),
                group=group,
                field=field,
                year=year,
                dates=[start, end],
                index=i,
                middle=middle,
                file=file,
                position=position,
                kind="stable" if same else "revision",
                title_id=uid("key", public_text.norm(title)),
                first=first,
                last=last,
            )
        )
    return rows, dict(counts)


def tokens(value):
    return writing.TOKEN.findall(value.casefold())


def select(pool):
    authors, titles, passages = set(), set(), set()
    kept = []
    bins = Counter()
    for r in sorted(pool, key=lambda v: uid("drafts-sample", v["case"])):
        key = r["year"], r["kind"]
        if bins[key] >= (CONTROL if r["kind"] == "stable" else MAIN):
            continue
        content = {uid("passage", public_text.norm(r[k])) for k in ("first", "last")}
        if r["group"] in authors or r["title_id"] in titles or content & passages:
            continue
        authors.add(r["group"])
        titles.add(r["title_id"])
        passages.update(content)
        kept.append(r)
        bins[key] += 1
    for year in YEARS:
        choices = [r for r in kept if r["year"] == year and r["kind"] == "revision"]
        chosen = {v["case"] for v in sorted(choices, key=lambda v: uid("drafts-prompt", v["case"]))[:REQUEST]}
        for r in kept:
            if r["year"] == year:
                r["request"] = r["case"] in chosen
    return kept


def prepare():
    files = hashes()
    if len(files) != 10 or any(sha256(RAW / name) != expected for name, expected in files.items()):
        raise ValueError("Unverified revision archive")
    prior = previous()
    pool = []
    stats = {}
    for year in YEARS:
        rows, counts = candidates(year, prior)
        pool.extend(rows)
        stats[str(year)] = counts
        print(year, counts, flush=True)
    selected = select(pool)
    for year in YEARS:
        group = [r for r in selected if r["year"] == year]
        stats[str(year)]["retained"] = dict(Counter(r["kind"] for r in group))
        stats[str(year)]["generated_tasks"] = sum(r["request"] for r in group)
        print(year, len(group), stats[str(year)]["retained"], stats[str(year)]["generated_tasks"], flush=True)
    write(PRIVATE, selected)
    write(PAPERS, ({k: v for k, v in r.items() if k not in ("first", "last", "title_id")} for r in selected))
    save_json(
        SELECTION,
        dict(
            version=VERSION,
            sources=files,
            public=sha256(PAPERS),
            inputs=sha256(PRIVATE),
            cohorts=stats,
            fields=dict(Counter(r["field"] for r in selected)),
        ),
    )


def subjects():
    cfg = load_json(SELECTION)
    if cfg["version"] != VERSION or cfg["inputs"] != sha256(PRIVATE):
        raise ValueError("Rebuild historical draft selections")
    return list(read(PRIVATE))


def jobs():
    for r in subjects():
        if r["request"]:
            yield dict(
                case=r["case"],
                source="revisions",
                domain=D,
                task="revision",
                instruction=PROMPT + r["first"],
                max_tokens=512,
            )


if __name__ == "__main__":
    prepare()
