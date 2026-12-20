"""Independent Chinese literary controls drawn from the archived pages themselves."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date, datetime
from itertools import zip_longest
from pathlib import Path

from . import page_history, period_sources
from .catalog import DATA, save_json, sha256
from .common import read, uid, write
from .samples_text import candidates, clean

WORK = Path("work/writer-check")
INPUTS = WORK / "tasks.jsonl.gz"
GENERATIONS = WORK / "answers"
HOME = DATA / "writer"
META = HOME / "selection.json"
VERSION = "writer-archive-v1"
DOMAINS = ("personal-essay", "fiction")
CAP = dict(zip(DOMAINS, (512, 384), strict=True))
PATTERN = re.compile(r"chinawriter\.com\.cn/n1/20(?:1[6-9]|2[01])/[0-9]{4}/c4040(17|18)-[0-9]+\.html")
SIZE = 24
PREFIXES = ("writer-cc/", "writer-ia/")
ARCHIVES = ("commoncrawl", "wayback")


def domain(page):
    m = PATTERN.fullmatch(page)
    if not m:
        raise ValueError("Unexpected article path")
    return "personal-essay" if m[1] == "18" else "fiction"


def signed(entries):
    return uid(
        VERSION,
        [
            (name, r["sha256"], r["created"], r["revision"])
            for name, r in sorted(entries.items())
            if name.startswith(PREFIXES)
        ],
        length=64,
    )


def decode(entry, blob):
    url, body = page_history.payload(entry, blob)
    page = page_history.key(url)
    if entry["collection"] == "wayback" and domain(page) != "fiction":
        raise ValueError("Wayback supplement restricted to fiction")
    when = datetime.strptime(entry["created"], "%Y%m%d%H%M%S").date().isoformat()
    token = uid("writer-archive", page, entry["created"], entry["revision"])
    if (
        entry["asof"] != when
        or not "2016" <= when < "2022"
        or entry["name"]
        != (
            "writer-cc/" + token + ".warc.gz"
            if entry["collection"] == "commoncrawl"
            else "writer-ia/" + token + ".html"
        )
        or "?" in url
        or "#" in url
    ):
        raise ValueError("Wrong archived page or digest")
    return page, body


def article(body, asof, d, stats):
    from bs4 import BeautifulSoup

    doc = BeautifulSoup(body, "html.parser")
    info = doc.select_one(".end_info")
    m = re.search(
        r"[|｜]\s*(.{2,24}?)\s*(201\d|202[01])年(\d+)月(\d+)日",
        info.get_text(" ", strip=True) if info else "",
    )
    if not m:
        stats["missing_layout" if not info or not info.get_text(strip=True) else "unparsed_byline_date"] += 1
        return
    year = int(m[2])
    if date(year, int(m[3]), int(m[4])).isoformat() > asof:
        stats["late"] += 1
        return
    author = re.split(r"[\s、,，/]", m[1].strip())[0]
    if not 2 <= len(author) <= 12 or re.search(
        r"记者|责任编辑|编辑部|^来源|团队|佚名|编辑：|编辑:|作者：|作者:|匿名", author
    ):
        stats["byline"] += 1
        return
    paragraphs = [
        clean(p.get_text())
        for p in doc.select(".end_article p")
        if not p.find(["code", "img", "script", "style"])
    ]
    paragraphs = [
        s
        for s in paragraphs
        if len(s) >= 10
        and not re.search(
            r"作者[：系]|版权|责编|转载请|【|】|参考文献|编辑：|原文链接|招聘|邮箱|刊载于|原载于", s
        )
    ]
    if len(paragraphs) < 3 or (d == "personal-essay" and "我" not in "".join(paragraphs)):
        stats["structure"] += 1
        return
    return uid("group", "writer:" + author), year, paragraphs


def canonical(s):
    return "".join(c for c in clean(s).casefold() if c.isalnum())


def grams(s, size=SIZE):
    for i in range(len(s) + 1 - size):
        yield s[i : i + size]


def prior():
    """Use the historical controls and prompts, before any new models are loaded."""
    groups = set()
    observed = set()
    for source in ("text", "qa"):
        for r in read(f"work/{source}.jsonl.gz"):
            if r["lang"] == "zh":
                groups.add(r["group"])
                observed.update(grams(canonical(r["context"] + r["human"])))
    return groups, observed


def queue(items):
    for source in ARCHIVES:
        yield from by_year([x for x in items if x["archive"] == source])


def by_year(items):
    years = defaultdict(list)
    for item in items:
        years[item["year"]].append(item)
    strata = sorted(years, key=lambda y: uid(VERSION, "year", y))
    by_year = [sorted(years[y], key=lambda v: uid(VERSION, "article", v["key"])) for y in strata]
    for row in zip_longest(*by_year):
        for item in row:
            if item:
                yield item


def select(pools, groups, observed, stats, limits=CAP):
    # Work through essays first, then fiction. A byline can enter at most once across both.
    selected = []
    bylines = set()
    for d in DOMAINS:
        counts = stats[d]
        for item in queue(pools[d]):
            group = item["group"]
            if group in groups:
                counts["primary_byline"] += 1
                continue
            if group in bylines:
                counts["repeated_byline"] += 1
                continue
            if counts["kept"] >= limits[d]:
                counts["cap"] += 1
                continue
            choices = sorted(item["choices"], key=lambda x: uid(VERSION, "excerpt", item["key"], x[0]))
            for anchor, ctx, human in choices:
                current = canonical(ctx + human)
                if any(z in observed for z in grams(current)):
                    continue
                case = uid(VERSION, item["key"], anchor)
                record = dict(
                    case=case,
                    group=uid(VERSION, "author", group),
                    domain=d,
                    lang="zh",
                    year=item["year"],
                    asof=item["asof"],
                    source=item["source"],
                    archive=item["archive"],
                    split="external",
                    task="continue",
                    context=ctx,
                    human=human,
                )
                selected.append(record)
                observed.update(grams(current))
                bylines.add(group)
                counts["kept"] += 1
                break
            else:
                counts["overlap"] += 1
    return selected


def collect(entries):
    stats = {d: Counter() for d in DOMAINS}
    pools = {d: [] for d in DOMAINS}
    originals = page_history.original_lookup(entries)
    seen = set()
    digests = set()
    for name, entry in sorted(entries.items()):
        if not name.startswith(PREFIXES):
            continue
        page, body = decode(entry, period_sources.checked(entries, name).read_bytes())
        d = domain(page)
        counts = stats[d]
        counts["pages"] += 1
        if page in originals or page in seen:
            raise ValueError("Repeated control page")
        seen.add(page)
        if entry["revision"] in digests:
            counts["duplicate"] += 1
            continue
        digests.add(entry["revision"])
        parsed = article(body, entry["asof"], d, counts)
        if not parsed:
            continue
        group, year, paragraphs = parsed
        visible = page_history.normalize(page_history.visible(body))
        pool = [
            (i, x, y)
            for i, x, y in candidates(paragraphs, "zh")
            if page_history.verify(visible, page_history.normalize(x), page_history.normalize(y))["ordered"]
            and len(canonical(x)) >= SIZE
            and len(canonical(y)) >= SIZE
        ]
        if not pool:
            counts["no_excerpt"] += 1
            continue
        pools[d].append(
            dict(
                key=uid(VERSION, page),
                source=name,
                group=group,
                year=year,
                asof=entry["asof"],
                choices=pool,
                archive=entry["collection"],
            )
        )
    return stats, pools


def prepare():
    entries = period_sources.inventory()
    stats, pools = collect(entries)
    groups, observed = prior()
    selected = select(pools, groups, observed, stats)
    if len(selected) != len({r["case"] for r in selected}) or len(selected) != len(
        {r["group"] for r in selected}
    ):
        raise ValueError("Repeated control")
    counts = Counter(r["domain"] for r in selected)
    for d, c in stats.items():
        if not 0 < counts[d] == c["kept"] <= CAP[d] or sum(c.values()) != 2 * c["pages"]:
            raise ValueError("Missing articles in selection flow")
    write(INPUTS, selected)
    spec = dict(
        version=VERSION,
        stats=stats,
        inputs=sha256(INPUTS),
        archive=signed(entries),
        by_archive={d: Counter(r["archive"] for r in selected if r["domain"] == d) for d in DOMAINS},
        years={d: Counter(r["year"] for r in selected if r["domain"] == d) for d in DOMAINS},
    )
    save_json(META, spec)
    print(spec, flush=True)


if __name__ == "__main__":
    prepare()
