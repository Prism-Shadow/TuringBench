"""Build a private whole-prose corpus from verified historical snapshots (no downloads)."""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from zipfile import ZipFile

from bs4 import BeautifulSoup
from core import (
    DATA,
    LAB,
    SOURCES,
    SPLITS,
    WORK,
    canon,
    hash_file,
    index,
    normalize,
    read,
    require,
    save,
    save_rows,
    sha,
    size,
    uid,
)
from markdown_it import MarkdownIt

from turingbench.origin import writer_source as writer
from turingbench.origin.period_sources import inventory
from turingbench.origin.samples_text import EXCLUDE

FILTER = re.compile(
    r"(?i)https?://|www[.]|\w+@[\w.]+[.]\w+|\d{11,}|<\||[\x00\ufffd]|(?:私信|微信|手机号|责编|作者简介|未经许可|©)|(?:exploit|security advisory|cryptograph|attack|vulnerability|cipher|credential|encrypt|password|hacking|bypass|cryptanalysis|decrypt|encryption|infection|biological|漏洞|密码学|加密|解密|攻击)"
)
MD = MarkdownIt("commonmark", {"html": False})
# These are historical observations for local research. Public releases include only locators.
TYPES = {
    "oi.zip": (
        "zh-tutorial",
        r"^docs/(?:basic|math|dp|search|graph|geometry|ds|string|misc|intro|lang|tools|contest)/.+\.md$",
    ),
    "go.zip": ("en-blog", r"^_content/blog/[^/]+\.md$"),
    "rustblog.zip": ("en-blog", r"posts/\d{4}-.+\.md$"),
    "swift.zip": ("en-proposal", r"^proposals/\d.*\.md$"),
    "rfc.zip": ("en-proposal", r"^text/\d.*\.md$"),
}


def match(name, entries):
    entry = entries[name]
    path = LAB / "raw" / name
    require(
        hash_file(path) == entry["sha256"] and "1800" <= entry["asof"][:4] < "2022",
        f"bad historical file {name}",
    )
    return path, entry


def prose():
    meta = inventory()
    # This existing source list already has unique bylines and verified archive dates.
    for item in read(LAB / "work/writer-check/tasks.jsonl.gz"):
        name = item["source"]
        file, entry = match(name, meta)
        page, body = writer.decode(entry, file.read_bytes())
        doc = BeautifulSoup(body, "html.parser")
        parsed = writer.article(body, entry["asof"], item["domain"], Counter())
        require(
            parsed is not None
            and writer.uid(writer.VERSION, "author", parsed[0]) == item["group"]
            and parsed[1] == int(item["year"]),
            name,
        )
        dom = "zh-fiction" if item["domain"] == "fiction" else "zh-essay"
        headline = doc.select_one("h1") or doc.title
        heading = re.split(r"——|--|(?:[|_]|-中国作家网)", headline.get_text(strip=True) if headline else "")[
            0
        ].strip()
        title = normalize(
            re.split(r"--|[|_]|-中国作家网", doc.title.get_text(strip=True) if doc.title else heading)[0]
        )
        paragraphs = []
        for p in doc.select(".end_article p"):
            s = normalize(p.get_text(strip=False))
            if (
                not s
                or p.find(["script", "img", "style", "code"])
                or re.search(
                    r"(?:作者[：系]|版权|责编|转载请|参考文献|编辑：|原文链接|招聘|邮箱|刊载于|原载于|作者简介|转自：|本文刊发|^本文发表于|中国作家网)",
                    s,
                )
            ):
                continue
            if s == heading:
                continue
            paragraphs.append(s)
        body = "\n\n".join(paragraphs)
        scope = "article"
        # Use the opening through the last intact paragraph, clearly marked, only for long fiction.
        if size(body, "zh") > 2350 and dom == "zh-fiction":
            pars = []
            for p in paragraphs:
                if size("\n".join(pars + [p]), "zh") > 1900:
                    break
                pars.append(p)
            body = "\n\n".join(pars)
            scope = "opening"
        yield dict(
            title=title,
            brief_heading=heading,
            domain=dom,
            lang="zh",
            text=body,
            scope=scope,
            year=int(item["year"]),
            asof=entry["asof"],
            source=name,
            url="https://www." + page,
            origin_sha256=entry["sha256"],
            group=parsed[0],
            locator=page,
            provenance="writer-check/" + item["case"],
            rights="Local research only. Original authors retain their rights.",
        )


def front(raw, name, path):
    date = None
    title = ""
    author = ""
    text = raw
    if name in ("rustblog.zip", "go.zip"):
        intro = re.match(r"(?s)^---\n(.*?)\n---\s*\n(.*)$", raw)
        if not intro:
            return None
        headers, text = intro.groups()
        title_match = re.search(r"(?m)^title:\s*(.*)", headers)
        if not title_match:
            return None
        title = title_match[1].strip(" \"'")
        match = re.search(r"(?mi)^(?:by|author|authors):\s*(?:- )?(.+)$", headers)
        if match:
            author = match[1].strip()
        year = re.search(r"(?:date:\s*|/)((?:19|20)\d\d)-\d\d-\d\d", path + "\n" + headers)
        if year:
            date = int(year[1])
        if not author or not date:
            return None
    elif name == "oi.zip":
        title = path.rsplit("/", 1)[-1][:-3].replace("-", " ")
    else:
        m = re.search(r"^#\s+(.+)", raw, re.M)
        title = m[1] if m else path.rsplit("/", 1)[-1][:-3].replace("-", " ")
        if name == "swift.zip":
            match = re.search(r"(?mi)^\s*[-*]?\s*authors?:\s*\[?([^\],(\n]+)", raw[:2000])
            if match:
                author = match[1]
        # RFC archives lack reliable byline data. Group by document.
        first = re.search(r"(?mi)^#+\s*(?:summary|introduction|motivation)\b", raw)
        if not first:
            return None
        text = raw[first.start() :]
    author = re.sub(r"[\[(].*", "", author.strip(" -\"'")).casefold().strip()
    group = uid("tech", "author", author) if len(author) > 2 else uid("tech", "doc", name, path)
    return title, group, date, text


def markdown(text, lang):
    # Keep expository paragraphs. Remove code blocks, title metadata, links, footers, captions.
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.split(
        r"(?im)^#+\s*(?:appendix|copyright|acknowledg|references|learn more|footnotes|参考|致谢|例题|相关链接)",
        text,
    )[0]
    text = re.sub(r"(?ms)^\$\$.*?^\$\$\s*$", " ", text)
    text = re.sub(r"(?m)^\s{0,3}(?:!\[.*|<[^>]+>.*|{{.*|\[.+\]:\s*.*|!!!.*)$", "", text)
    seq = MD.parse(text)
    paras = []
    for i, t in enumerate(seq):
        if t.type != "inline" or not i or seq[i - 1].type != "paragraph_open":
            continue
        if re.search(
            r"(?mi)^(?:feature name|start date|tracking issue|rfc pr|rust issue|implementation|status|authors?|proposal|review manager|discussions?|copyright|tags|by)\s*:",
            t.content,
        ):
            continue
        body = normalize(
            "".join(
                (sub.content if sub.type in ("text", "code_inline") else " ") for sub in (t.children or [])
            )
        )
        if (
            not body
            or size(body, lang) < 9
            or re.search(
                r"[\[\]{}`$#|\\]|<[^>]+>|https?://|(?:\b(?:RFC PR|Rust Issue|Implementation history)\b)|^[^a-zA-Z\u3400-\u9fff]*(?:图\s*\d+|表\s*\d+)",
                body,
            )
        ):
            continue
        if lang == "zh":
            if size(body, lang) < len(body) * 0.42:
                continue
        if re.search(
            r"(?i)^\s*(?:see |for (?:more|additional) |thanks (?:to|again)|click |follow us|edit:|update:)|translat(?:ed|ion) (?:from|by)|邮箱|作者|译者|贡献者",
            body,
        ):
            continue
        paras.append(body)
    return "\n\n".join(paras)


def technical():
    meta = inventory()
    for name, (domain, pattern) in TYPES.items():
        path, entry = match(name, meta)
        lang = domain[:2]
        with ZipFile(path) as z:
            for loc in sorted(z.namelist()):
                key = loc.split("/", 1)[-1]
                if not re.search(pattern, key):
                    continue
                text = z.read(loc).decode("utf-8-sig", "replace").replace("\r\n", "\n")
                record = front(text, name, key)
                if not record:
                    continue
                title, group, year, body = record
                if (year or 2021) >= 2022:
                    continue
                cleaned = markdown(body, lang)
                url = f"https://github.com/{entry['collection']}/blob/{entry['revision']}/{key}"
                yield dict(
                    title=normalize(title)[:165],
                    domain=domain,
                    lang=lang,
                    text=cleaned,
                    scope="prose",
                    year=year or int(entry["asof"][:4]),
                    asof=entry["asof"],
                    source=name,
                    url=url,
                    origin_sha256=entry["sha256"],
                    group=group,
                    locator=key,
                    provenance="commit/" + entry["revision"],
                    rights="Local research. See source repository and individual file terms.",
                )


def choose():
    seen = set()
    # Near-duplicate paragraph and version filters before assigning folds.
    shingles = Counter()
    stats = Counter()
    keep = []
    for row in [*prose(), *technical()]:
        d = row["domain"]
        stats[d, "candidates"] += 1
        length = size(row["text"], row["lang"])
        lower, upper = {
            "zh-essay": (520, 2350),
            "zh-fiction": (520, 2350),
            "zh-tutorial": (360, 1950),
            "en-blog": (250, 1250),
            "en-proposal": (280, 1250),
        }[d]
        if not lower <= length <= upper or row["text"].count("\n\n") < 3:
            stats[d, "length"] += 1
            continue
        if any(x.search(row["text"] + " " + row["title"]) for x in (EXCLUDE, FILTER)):
            stats[d, "safety"] += 1
            continue
        if not row["title"] or len(row["title"]) > 180:
            stats[d, "title"] += 1
            continue
        s = canon(row["text"])
        chunks = {sha(s[i : i + 54])[:16] for i in range(0, len(s) - 53, 12)}
        if sha(s) in seen or sum(c in shingles for c in chunks) > 0.12 * len(chunks):
            stats[d, "repeat"] += 1
            continue
        seen.add(sha(s))
        shingles.update(chunks)
        # Bound the contribution of any single identified byline.
        if sum(v["group"] == row["group"] for v in keep) >= 7:
            stats[d, "byline_cap"] += 1
            continue
        row.update(id=uid("article-v1", row["source"], row["locator"]), units=length, sha256=sha(row["text"]))
        keep.append(row)
        stats[d, "ok"] += 1
    return keep, {
        d: {k: n for (dm, k), n in stats.items() if dm == d} for d in sorted({dm for dm, k in stats})
    }


def assign(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    domains = Counter(r["domain"] for r in rows)
    parts = dict(train=0.60, dev=0.10, cal=0.13, test=0.17)
    counts = Counter()
    for group in sorted(groups, key=lambda g: (-len(groups[g]), uid("split order", g))):
        local = Counter(r["domain"] for r in groups[group])

        def cost(p):
            return sum((2 * counts[d, p] * n + n * n) / (parts[p] * domains[d]) for d, n in local.items())

        chosen = min(SPLITS, key=lambda p: (cost(p), uid("tie", group, p)))
        for row in groups[group]:
            row["split"] = chosen
            counts[row["domain"], chosen] += 1
    return sorted(rows, key=lambda x: x["id"])


def build():
    rows, stats = choose()
    rows = assign(rows)
    for d in sorted({r["domain"] for r in rows}):
        records = [r for r in rows if r["domain"] == d]
        stats[d]["splits"] = dict(Counter(r["split"] for r in records))
        stats[d]["scope"] = dict(Counter(r["scope"] for r in records))
        stats[d]["median"] = statistics.median(r["units"] for r in records)
        stats[d]["groups"] = len({r["group"] for r in records})
    print(stats, flush=True)
    if SOURCES.exists():
        existing = list(read(SOURCES))
        if rows != existing:
            # v1 cards used the page's H1 (the site's masthead). Keep it for reproducibility.
            original = [
                {
                    **{k: v for k, v in r.items() if k != "brief_heading"},
                    "title": r.get("brief_heading", r["title"]),
                }
                for r in rows
            ]
            require(existing == original, "Different source archive. Select a fresh TB_ASTRA_OUT.")
            save_rows(SOURCES, rows)
    else:
        save_rows(SOURCES, rows)
    save(WORK / "source_audit.json", stats)
    save_rows(DATA / "source_index.jsonl", ({k: v for k, v in r.items() if k != "text"} for r in rows))
    print("sources", len(index(SOURCES)), hash_file(SOURCES), flush=True)


if __name__ == "__main__":
    build()
