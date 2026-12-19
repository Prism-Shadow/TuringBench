"""Locate both sides of the historical excerpt boundary in fixed, pre-2022 editions of the book."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .catalog import RESULTS, matrix, save_json, schema, sha256, vector
from .common import RAW, RELEASE, read, uid, write

INDEX = RELEASE / "sources" / "files.jsonl.gz"
EVIDENCE = RELEASE / "sources" / "book-anchors.jsonl.gz"
SUMMARY = RESULTS / "book-history.json"
SOURCE = {"pg19.parquet": "train", "pg19test.parquet": "test"}
FIELDS = ("context", "human", "ordered", "adjacent")
CUTOFF = datetime(2022, 1, 1, tzinfo=timezone.utc)


def public_name(src):
    return "pg" if src.startswith("pg/") else src


def original_index():
    return {r["case"]: r for r in matrix("fiction") if r["source"] in SOURCE or r["source"] == "pg"}


def archives():
    out = {}
    for r in read(INDEX):
        if r["study"] != "book-snapshots":
            continue
        key = Path(r["name"]).stem
        if not key.isdecimal() or key in out:
            raise ValueError("Duplicate or invalid source")
        out[key] = r
    return out


def check_location(record, book, src, lang):
    part = urlsplit(record["url"])
    if part.scheme != "https" or record["name"] != f"book-check/{lang}/{book}.txt" or part.fragment:
        raise ValueError("Wrong edition")
    when = datetime.fromisoformat(record["created"].replace("Z", "+00:00"))
    if when.tzinfo is None or when >= CUTOFF:
        raise ValueError("Late or undated book")
    revision = record["revision"]
    if lang == "en":
        if (
            part.netloc != "storage.googleapis.com"
            or src not in SOURCE
            or part.path != f"/deepmind-gutenberg/{SOURCE[src]}/{book}.txt"
            or not revision.isdigit()
            or part.query != "generation=" + revision
        ):
            raise ValueError("Wrong PG-19 object")
    elif lang == "zh":
        if (
            part.netloc != "raw.githubusercontent.com"
            or part.query
            or src != "pg/" + book + ".txt"
            or not re.fullmatch(r"[a-f0-9]{40}", revision)
            or not re.fullmatch(
                r"/GITenberg/[-A-Za-z0-9_.]+_" + book + r"/" + revision + r"/" + book + r"(?:-\d+)?\.txt",
                part.path,
            )
        ):
            raise ValueError("Wrong Chinese commit")
    else:
        raise ValueError("Unknown language")


def content_id(raw, lang):
    # These are the source systems' own identifiers. SHA-256 in the inventory checks downloads separately.
    if lang == "en":
        return "md5Hash", base64.b64encode(hashlib.md5(raw).digest()).decode()
    header = f"blob {len(raw)}\0".encode("ascii")
    return "git_blob", hashlib.sha1(header + raw).hexdigest()


def normalize(text):
    from .samples_text import clean

    return re.sub(r"\s+", "", clean(text))


def letters(text):
    return re.sub(r"[\W_]", "", text)


def match(text, context, continuation):
    if not context or not continuation:
        raise ValueError("Empty reference")
    first = text.find(context)
    return dict(
        context=first >= 0,
        human=continuation in text,
        ordered=first >= 0 and text.find(continuation, first + len(context)) >= 0,
        adjacent=context + continuation in text,
    )


def endings(raw):
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def inspect_book(src, book, rows, mirror, original, conv):
    lang = rows[0]["lang"]
    values = []
    info = {}
    if original:
        check_location(original, book, src, lang)
        archived = RAW / original["name"]
        if archived.stat().st_size != original["size"] or sha256(archived) != original["sha256"]:
            raise ValueError("Changed snapshot")
        raw = archived.read_bytes()
        attr, digest = content_id(raw, lang)
        info = dict(
            name=original["name"],
            created=original["created"],
            revision=original["revision"],
            **{attr: digest},
            byte_equal=raw == mirror,
            line_equal=endings(raw) == endings(mirror),
        )
        text = raw.decode("utf-8-sig")
        if lang == "zh":
            text = conv(text)
        book_text = normalize(text)
        alnum = letters(book_text)
    for r in sorted(rows, key=lambda t: t["case"]):
        if r["source"] != src or r["lang"] != lang or uid("case", "fiction", src, r["locator"]) != r["case"]:
            raise ValueError("Unexpected locator")
        if r["locator"].split("#")[0] != book:
            raise ValueError("Wrong book")
        strong = weak = None
        if original:
            prompt, answer = normalize(r["context"]), normalize(r["human"])
            strong = match(book_text, prompt, answer)
            weak = match(alnum, letters(prompt), letters(answer))
        values.append(dict(case=r["case"], split=r["split"], strict=strong, alnum=weak))
    return dict(book=book, source=src, lang=lang, anchor=info or None, rows=values)


def editions(wanted):
    import pyarrow.parquet as pq

    for src in SOURCE:
        for batch in pq.ParquetFile(RAW / src).iter_batches(batch_size=8):
            for record in batch.to_pylist():
                book = record["url"].rstrip("/").split("/")[-1]
                if (src, book) in wanted:
                    yield src, book, record["text"].encode()
    for src, book in sorted(wanted):
        if src.startswith("pg/"):
            yield src, book, (RAW / src).read_bytes()


def collect():
    from opencc import OpenCC

    from .writing import features

    groups = defaultdict(list)
    index = original_index()
    columns = schema("fiction")["columns"]
    for r in read("work/text.jsonl.gz"):
        if r["domain"] != "fiction" or not (r["source"] in SOURCE or r["source"].startswith("pg/")):
            continue
        t = index.pop(r["case"])
        if (
            public_name(r["source"]) != t["source"]
            or any(r[k] != t[k] for k in ("group", "split", "lang", "year"))
            or vector(columns, features(r["human"])) != t["x"][0]
        ):
            raise ValueError("Mismatched human observation")
        groups[r["source"], r["locator"].split("#")[0]].append(r)
    if index:
        raise ValueError("Missing fiction cases")
    evidence = archives()
    conv = OpenCC("t2s").convert
    result = []
    for src, book, mirror in editions(groups):
        rows = groups.pop((src, book))
        result.append(inspect_book(src, book, rows, mirror, evidence.pop(book, None), conv))
        if len(result) % 25 == 0:
            print("books", len(result), flush=True)
    if groups or evidence:
        raise ValueError("Unmatched books")
    write(EVIDENCE, sorted(result, key=lambda r: r["book"]))
    print("books", len(result), "passages", sum(len(v["rows"]) for v in result), flush=True)


def validated():
    references = original_index()
    evidence = archives()
    seen = set()
    records = list(read(EVIDENCE))
    for r in records:
        anchor = r["anchor"]
        book, lang = r["book"], r["lang"]
        if not r["rows"] or book in seen:
            raise ValueError("Duplicate or empty book")
        seen.add(book)
        if anchor is not None:
            stored = evidence.pop(book)
            check_location(stored, book, r["source"], lang)
            if any(anchor[k] != stored[k] for k in ("name", "created", "revision")):
                raise ValueError("Changed anchor")
            if lang == "en":
                if len(base64.b64decode(anchor["md5Hash"], validate=True)) != 16:
                    raise ValueError("Wrong archive digest")
            elif not re.fullmatch(r"[a-f0-9]{40}", anchor["git_blob"]):
                raise ValueError("Wrong Git content hash")
            if anchor["byte_equal"] and not anchor["line_equal"]:
                raise ValueError("Invalid byte agreement")
        for obj in r["rows"]:
            first = references.pop(obj["case"])
            if (
                first["source"] != public_name(r["source"])
                or first["lang"] != lang
                or first["split"] != obj["split"]
            ):
                raise ValueError("Different original edition")
            for method in ("strict", "alnum"):
                z = obj[method]
                if anchor is None and z is None:
                    continue
                if (
                    anchor is None
                    or not z
                    or set(z) != set(FIELDS)
                    or any(type(t) is not bool for t in z.values())
                    or z["adjacent"]
                    and not z["ordered"]
                    or z["ordered"]
                    and not (z["context"] and z["human"])
                ):
                    raise ValueError("Inconsistent location")
            if anchor and any(obj["strict"][k] and not obj["alnum"][k] for k in FIELDS):
                raise ValueError("Looser match lost a strict occurrence")
    if references or evidence:
        raise ValueError("Incomplete provenance")
    return records


def count(rows, split):
    window = [(r, z) for r in rows for z in r["rows"] if split == "all" or z["split"] == split]
    books = {r["book"]: r["anchor"] for r, z in window}
    named = [b for b in books.values() if b is not None]
    matched = [z for r, z in window if r["anchor"] is not None]
    flags = {key: {k: sum(t[key][k] for t in matched) for k in FIELDS} for key in ("strict", "alnum")}
    return dict(
        n=len(window),
        books=len(books),
        snapshots=len(named),
        dates=dict(Counter(t["created"][:10] for t in named)),
        anchored=len(matched),
        byte_equal=sum(b["byte_equal"] for b in named),
        line_equal=sum(b["line_equal"] for b in named),
        **flags,
    )


def summarize():
    items = validated()
    out = {}
    for lang in ("all", "en", "zh"):
        rows = [r for r in items if lang == "all" or r["lang"] == lang]
        out[lang] = {k: count(rows, k) for k in ("all", "train", "dev", "cal", "test")}
        print(lang, out[lang]["all"], flush=True)
    save_json(SUMMARY, dict(fiction=schema("fiction")["sha256"], anchors=sha256(EVIDENCE), coverage=out))


def verify_online():
    """Recheck public cloud metadata and historical commit trees, without using the text archive."""
    import subprocess

    import requests

    items = validated()
    evidence = archives()
    expected = defaultdict(dict)
    chinese = {}
    for r in items:
        if not r["anchor"]:
            continue
        rec = evidence[r["book"]]
        path = urlsplit(rec["url"]).path
        if r["lang"] == "en":
            name = path.removeprefix("/deepmind-gutenberg/")
            expected[SOURCE[r["source"]]][name] = dict(
                name=name,
                timeCreated=rec["created"],
                generation=rec["revision"],
                size=str(rec["size"]),
                md5Hash=r["anchor"]["md5Hash"],
            )
        else:
            repo, rev, name = path.split("/")[2:]
            chinese[repo] = (rev, name, rec["created"], r["anchor"]["git_blob"], rec["size"])
    for split, targets in sorted(expected.items()):
        base = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
        params = dict(
            prefix=split + "/",
            fields="nextPageToken,items(name,timeCreated,generation,size,md5Hash)",
            maxResults=1000,
            startOffset=min(targets),
            endOffset=max(targets) + "~",
        )
        total = len(targets)
        while targets:
            response = requests.get(base, params=params, timeout=(15, 60))
            response.raise_for_status()
            data = response.json()
            for record in data.get("items", []):
                if record["name"] in targets and record != targets.pop(record["name"]):
                    raise ValueError("PG-19 metadata changed")
            if not data.get("nextPageToken"):
                break
            params["pageToken"] = data["nextPageToken"]
        if targets:
            raise ValueError("Missing PG-19 records")
        print("verified", split, total, flush=True)

    def api(key, fields):
        cmd = ["gh", "api", "--hostname", "github.com", key, "--jq", fields]
        return json.loads(subprocess.check_output(cmd, encoding="utf-8", timeout=45))

    for repo, (rev, name, date, blob, size) in sorted(chinese.items()):
        key = f"repos/GITenberg/{repo}"
        commit = api(key + "/git/commits/" + rev, "[.sha,.committer.date,.tree.sha]")
        if commit[:2] != [rev, date] or not re.fullmatch(r"[a-f0-9]{40}", commit[2]):
            raise ValueError("Changed Git commit")
        tree = api(key + "/git/trees/" + commit[2], '[.tree[]|select(.type=="blob")|[.path,.sha,.size]]')
        if [name, blob, size] not in tree:
            raise ValueError("Changed Git tree")
    print("verified GITenberg", len(chinese), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "summary", "verify-online"])
    args = parser.parse_args()
    {"collect": collect, "summary": summarize, "verify-online": verify_online}[args.stage]()
