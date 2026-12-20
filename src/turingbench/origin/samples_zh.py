"""Additional first-party Simplified Chinese articles. Only byte manifests leave the workspace."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from .common import RAW, read, summarize, write
from .samples_text import clean, eligible, excerpts, strip_markup, zitems


def articles():
    for folder, domain in (
        ("essay", "personal-essay"),
        ("fiction", "fiction"),
        ("meituan", "technical-blog"),
    ):
        for f in sorted((RAW / folder).glob("*.html")):
            doc = BeautifulSoup(f.read_bytes(), "html.parser")
            if folder == "meituan":
                info = doc.select_one(".vp-post-meta-left")
                if not info:
                    continue
                m = re.search(r"^(.+?)\s*(20[01]\d|202[01])-\d+-\d+$", info.get_text(" ", strip=True))
                pars = doc.select(".vp-page-content p")
            else:
                info = doc.select_one(".end_info")
                if not info:
                    continue
                m = re.search(
                    r"[|｜]\s*(.{2,24}?)\s*(201\d|202[01])年\d+月\d+日", info.get_text(" ", strip=True)
                )
                pars = doc.select(".end_article p")
            if not m:
                continue
            author = re.split(r"[\s、,，/]", m[1].strip())[0]
            if (
                not author
                or not 2 <= len(author) <= 12
                or re.search(r"记者|责任编辑|编辑部|^来源|团队|佚名|编辑", author)
            ):
                continue
            group = ("meituan:" if folder == "meituan" else "writer:") + author
            texts = [clean(p.get_text()) for p in pars if not p.find(["code", "img", "script", "style"])]
            texts = [
                s
                for s in texts
                if len(s) >= 10
                and not re.search(
                    r"作者[：系]|版权|责编|转载请|【|】|参考文献|编辑：|原文链接|招聘|邮箱|刊载于|原载于", s
                )
            ]
            if len(texts) < 3 or (folder == "essay" and "我" not in "".join(texts)):
                continue
            yield from excerpts(
                domain,
                f.relative_to(RAW).as_posix(),
                f.stem,
                group,
                int(m[2]),
                "zh",
                texts,
                5 if folder == "essay" else 7,
            )
    for name, raw in zitems("oi.zip", r"^docs/(ds|graph|dp|search|string|basic|math|geometry|misc)/.*\.md$"):
        # Mixed authorship. Use the whole article as a unit; contributors can recur across articles.
        lines = re.sub(r"(?ms)^ *\x60{3}.*?^ *\x60{3}", "\n", raw).splitlines()
        paragraphs = []
        for t in lines:
            if not t or re.search(r"^(\s|author:|#|!|\[|\||>|\+|=|\?|[-*] )|[{}]|[$]{2}", t):
                continue
            p = strip_markup(t)
            if len(p) >= 20 and eligible(p):
                paragraphs.append(p)
        yield from excerpts(
            "architecture", "oi.zip", name, "oi:" + name, 2021, "zh", ["".join(paragraphs)], 5
        )


def select():
    base = list(read("work/text-cases.jsonl.gz"))
    seen = {s for a in base for s in [a["human"], a["context"]]}
    result = []
    for r in articles():
        if r["human"] in seen or r["context"] in seen:
            continue
        seen.update([r["human"], r["context"]])
        result.append(r)
    return sorted(result, key=lambda r: r["case"])


if __name__ == "__main__":
    cases = select()
    summarize(cases)
    write("work/zh-cases.jsonl.gz", cases)
