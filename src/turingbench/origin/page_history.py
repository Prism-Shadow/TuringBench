"""Check complete paired snippets against pre-2022 page copies without publishing their text."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import unquote, urlsplit

from .catalog import DATA, load_json, save_json, sha256
from .common import ROOT, read, uid, write
from .fetch import AGENT
from .period_sources import BASE, checked, inventory

PAGES = ("meituan", "essay", "fiction")
WIKI = "public-001"
SOURCES = (*PAGES, WIKI)
DOMAINS = ("technical-blog", "personal-essay", "fiction")
ARCHIVES = ("commoncrawl", "wayback", "wikisource")
EVIDENCE = BASE / "pages.jsonl.gz"
COPIES = BASE / "copies.jsonl.gz"
SUMMARY = BASE / "pages.json"
FLAGS = ("context", "human", "ordered", "adjacent")
PUBLIC = ROOT / "02_questions/writing/personal-essay/public"


def key(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.port not in (None, {"http": 80, "https": 443}.get(parts.scheme))
    ):
        raise ValueError("Expected source page")
    return parts.hostname.removeprefix("www.") + parts.path


def visible(body):
    from bs4 import BeautifulSoup

    doc = BeautifulSoup(body, "html.parser")
    for el in doc.find_all(["head", "script", "style", "template", "noscript"]):
        el.decompose()
    return doc.get_text()


def normalize(text, plain=False):
    from .samples_text import clean

    s = "".join(clean(text).split())
    if plain:
        s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return s


def verify(text, context, answer):
    if not context or not answer:
        raise ValueError("Empty evidence segment")
    index = text.find(context)
    return dict(
        context=index >= 0,
        human=answer in text,
        ordered=index >= 0 and text.find(answer, index + len(context)) >= 0,
        adjacent=context + answer in text,
    )


def compare(text, context, answer):
    return {
        level: verify(*(normalize(q, plain) for q in (text, context, answer)))
        for level, plain in (("strict", False), ("relaxed", True))
    }


def cc_record(blob, entry):
    if (
        not entry["url"].startswith("https://data.commoncrawl.org/crawl-data/CC-MAIN-")
        or entry["byte_start"] < 0
        or entry["byte_end"] + 1 - entry["byte_start"] != len(blob)
    ):
        raise ValueError("Invalid archive range")
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        data = stream.read(5000001)
    head, sep, rest = data.partition(b"\r\n\r\n")
    fields = {
        k.lower(): v.strip()
        for line in head.decode("utf-8").splitlines()
        if ": " in line
        for k, v in [line.split(": ", 1)]
    }
    if (
        len(data) > 5000000
        or not sep
        or not head.startswith(b"WARC/")
        or fields.get("warc-type") != "response"
        or fields["warc-payload-digest"] != "sha1:" + entry["revision"]
        or re.sub("[^0-9]", "", fields["warc-date"])[:14] != entry["created"]
    ):
        raise ValueError("Invalid WARC response")
    size = int(fields["content-length"])
    http, sep, body = rest[:size].partition(b"\r\n\r\n")
    if (
        not 1 <= size <= len(rest)
        or not sep
        or rest[size:].strip()
        or not re.match(rb"HTTP/\d(?:\.\d)? 200\b", http)
        or not re.search(rb"(?im)^content-type:\s*text/html\b", http)
    ):
        raise ValueError("Unexpected HTTP record")
    return fields["warc-target-uri"], body


def payload(entry, blob):
    if entry["collection"] == "wayback":
        prefix = "https://web.archive.org/web/" + entry["created"] + "id_/"
        dt = parsedate_to_datetime(entry["mtime"]).astimezone(timezone.utc)
        if not entry["url"].startswith(prefix) or dt.strftime("%Y%m%d%H%M%S") != entry["created"]:
            raise ValueError("Invalid Wayback timestamp")
        url, body = entry["url"][len(prefix) :], blob
    elif entry["collection"] == "commoncrawl":
        url, body = cc_record(blob, entry)
    else:
        raise ValueError("Unexpected page archive")
    digest = base64.b32encode(hashlib.sha1(body).digest()).decode("ascii")
    if digest != entry["revision"]:
        raise ValueError("CDX digest does not match payload")
    return url, body


def web_record(entry, blob, originals):
    url, body = payload(entry, blob)
    name = originals[key(url)]
    return name, url, visible(body)


def wiki_copies():
    result = {}
    for record in PUBLIC.glob("pub-*/record.json"):
        item = load_json(record)
        address = unquote(key(item["source"]["url"]))
        if address.startswith("zh.wikisource.org/wiki/"):
            result[address] = item["id"]
    return result


def wiki_record(blob):
    from opencc import OpenCC

    text = re.sub(r"<!--.*?-->", "", blob.decode("utf-8"), flags=re.S)
    text = re.sub(r"\[\[(?:[^\[\]|]+\|)?([^\[\]|]+)\]\]", r"\1", text)
    text = re.sub(r"'{2,5}", "", text)
    return OpenCC("t2s").convert(text)


def original_lookup(entries):
    mapping = {}
    for name, entry in entries.items():
        if name.split("/")[0] in PAGES:
            if mapping.setdefault(key(entry["url"]), name) != name:
                raise ValueError("Duplicate original address")
    return mapping


def check_copy(row, entries, originals, wiki):
    proof = entries[row["name"]]
    source = row["source"]
    address = row["url"]
    if (
        not "1900-01-01" <= row["asof"] < "2022-01-01"
        or row["asof"] != proof["asof"]
        or row["sha256"] != proof["sha256"]
        or row["archive"] not in ARCHIVES
    ):
        raise ValueError("Copy mismatch")
    if row["archive"] == "wikisource":
        if (
            source != WIKI
            or proof["collection"] != unquote(key(address))
            or wiki[proof["collection"]] != row["page"]
            or row["name"] != "period/zhu-" + proof["revision"] + ".txt"
            or proof["created"][:10] != row["asof"]
            or proof["url"]
            != "https://zh.wikisource.org/w/index.php?oldid=" + proof["revision"] + "&action=raw"
            or not re.fullmatch("[a-f0-9]{40}", row["api_sha1"])
        ):
            raise ValueError("Wrong Wikisource revision")
    else:
        primary = originals[key(address)]
        timestamp = datetime.strptime(proof["created"], "%Y%m%d%H%M%S")
        token = uid("period", primary, proof["collection"], proof["created"], proof["revision"])
        ext = "html" if row["archive"] == "wayback" else "warc.gz"
        if (
            source != primary.split("/")[0]
            or row["page"] != primary
            or timestamp.date().isoformat() != row["asof"]
            or proof["collection"] != row["archive"]
            or not "1900-01-01" <= entries[primary]["asof"] <= row["asof"]
            or row["name"] != f"page-anchors/{proof['collection']}/{token}.{ext}"
            or not re.fullmatch("[A-Z2-7]{32}", proof["revision"])
        ):
            raise ValueError("Wrong original address or capture time")


def expected(entries):
    return {name for name in entries if name.startswith(("period/zhu-", "page-anchors/"))}


def copies(entries):
    originals = original_lookup(entries)
    wiki = wiki_copies()
    for name in sorted(expected(entries)):
        entry = entries[name]
        blob = checked(entries, name).read_bytes()
        item = dict(name=name, sha256=entry["sha256"], asof=entry["asof"])
        if name.startswith("period/"):
            item.update(
                page=wiki[entry["collection"]],
                source=WIKI,
                url="https://" + entry["collection"],
                archive="wikisource",
                api_sha1=hashlib.sha1(blob).hexdigest(),
            )
            text = wiki_record(blob)
        else:
            primary, url, text = web_record(entry, blob, originals)
            item.update(page=primary, source=primary.split("/")[0], url=url, archive=entry["collection"])
        check_copy(item, entries, originals, wiki)
        yield item, text


def public():
    return {
        r["case"]: dict(domain=domain, **{k: r[k] for k in ("case", "group", "source", "year", "split")})
        for domain in DOMAINS
        for r in read(DATA / (domain + ".jsonl.gz"))
        if r["source"] in SOURCES
    }


def collect():
    entries = inventory()
    primary = public()
    records = {}
    by_page = defaultdict(list)
    for path in ("work/zh-cases.jsonl.gz", "work/text-cases.jsonl.gz"):
        for row in read(path):
            case = row["case"]
            if case not in primary:
                continue
            meta = primary.pop(case)
            if (
                any(meta[k] != row[k] for k in ("domain", "year", "split", "group"))
                or meta["source"] != row["source"].split("/")[0]
            ):
                raise ValueError("Original case mismatch")
            page = row["locator"].split("#")[0] if meta["source"] == WIKI else row["source"]
            records[case] = dict(**meta, page=page, copies=[])
            by_page[page].append(row)
    if primary:
        raise ValueError("Missing page candidates")
    all_copies = []
    for item, text in copies(entries):
        all_copies.append(item)
        for r in by_page[item["page"]]:
            outcome = compare(text, r["context"], r["human"])
            records[r["case"]]["copies"].append(dict(name=item["name"], **outcome))
    write(COPIES, all_copies)
    write(EVIDENCE, (records[k] for k in sorted(records)))
    print(len(all_copies), len(records), flush=True)


def flags(obj):
    a, b = obj["strict"], obj["relaxed"]
    if any(
        set(x) != set(FLAGS)
        or any(type(v) != bool for v in x.values())
        or x["ordered"]
        and not (x["human"] and x["context"])
        or x["adjacent"]
        and not x["ordered"]
        for x in (a, b)
    ) or any(a[k] and not b[k] for k in FLAGS):
        raise ValueError("Inconsistent historical match")


def validated():
    entries = inventory()
    originals = original_lookup(entries)
    wiki = wiki_copies()
    lookup = {}
    by_page = defaultdict(list)
    seen = set()
    for item in read(COPIES):
        check_copy(item, entries, originals, wiki)
        pair = item["page"], item["archive"]
        if pair in seen or item["name"] in lookup:
            raise ValueError("Duplicate historical page")
        seen.add(pair)
        lookup[item["name"]] = item
        by_page[item["page"]].append(item["name"])
    if set(lookup) != expected(entries):
        raise ValueError("Missing copies")
    primary = public()
    rows = {}
    for row in read(EVIDENCE):
        meta = primary.pop(row["case"])
        page = row["page"]
        if (
            any(row[k] != v for k, v in meta.items())
            or not 0 < row["year"] < 2022
            or [x["name"] for x in row["copies"]] != by_page[page]
        ):
            raise ValueError("Inconsistent article match")
        if row["source"] == WIKI:
            base = PUBLIC / page / "record.json"
            if (
                page not in wiki.values()
                or not base.is_file()
                or int(load_json(base)["source"]["publication_date"][:4]) != row["year"]
            ):
                raise ValueError("Invalid local text")
        elif (
            page.split("/")[0] != row["source"]
            or not page in originals.values()
            or row["year"] != int(entries[page]["asof"][:4])
        ):
            raise ValueError("Page metadata changed")
        for obj in row["copies"]:
            flags(obj)
        rows[row["case"]] = row
    if primary:
        raise ValueError("Missing case")
    return lookup, rows


def confirmed(row, level="strict", field="ordered"):
    return any(r[level][field] for r in row["copies"])


def describe(rows):
    return dict(
        pairs=len(rows),
        pages=len({r["page"] for r in rows}),
        with_copy=sum(bool(r["copies"]) for r in rows),
        archived_pages=len({r["page"] for r in rows if r["copies"]}),
        confirmed_pages=len({r["page"] for r in rows if confirmed(r)}),
        all_confirmed_pages=len({r["page"] for r in rows} - {r["page"] for r in rows if not confirmed(r)}),
        **{
            level: {field: sum(confirmed(r, level, field) for r in rows) for field in FLAGS}
            for level in ("strict", "relaxed")
        },
    )


def summary():
    lookup, rows = validated()
    result = {}
    for source in [*SOURCES, "all"]:
        data = [r for r in rows.values() if source == "all" or r["source"] == source]
        result[source] = describe(data)
        result[source]["by_archive"] = {}
        for archive in ARCHIVES:
            chosen = [
                r
                for r in lookup.values()
                if r["archive"] == archive and (source == "all" or r["source"] == source)
            ]
            if chosen:
                selected = [
                    dict(r, copies=[obj for obj in r["copies"] if lookup[obj["name"]]["archive"] == archive])
                    for r in data
                ]
                result[source]["by_archive"][archive] = dict(copies=len(chosen), **describe(selected))
        result[source]["both"] = sum(len(r["copies"]) > 1 for r in data)
        result[source]["inconsistent"] = sum(
            confirmed(r) and not all(x["strict"]["ordered"] for x in r["copies"]) for r in data
        )
        print(
            source, result[source]["pairs"], result[source]["with_copy"], result[source]["strict"], flush=True
        )
    save_json(SUMMARY, dict(evidence=sha256(EVIDENCE), copies=sha256(COPIES), results=result))


def verify_online():
    """Query only the four public revisions, without contributors or any excerpts."""
    import requests

    for row in read(COPIES):
        if row["archive"] != "wikisource":
            continue
        info = inventory()[row["name"]]
        with requests.get(
            "https://zh.wikisource.org/w/api.php",
            params=dict(
                action="query",
                format="json",
                formatversion=2,
                prop="revisions",
                revids=info["revision"],
                rvprop="ids|timestamp|sha1",
            ),
            timeout=30,
            headers={"User-Agent": AGENT},
        ) as response:
            response.raise_for_status()
            (page,) = response.json()["query"]["pages"]
            (revision,) = page["revisions"]
            if (
                str(revision["revid"]) != info["revision"]
                or revision["timestamp"] != info["created"]
                or "zh.wikisource.org/wiki/" + page["title"] != info["collection"]
                or revision["sha1"] != row["api_sha1"]
            ):
                raise ValueError("Wikisource revision metadata changed")
            print(row["page"], info["revision"], flush=True)
        time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["collect", "summary", "verify-online"])
    {"collect": collect, "summary": summary, "verify-online": verify_online}[p.parse_args().step]()
