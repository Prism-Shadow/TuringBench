"""Corroborate English controls using the dated Hugging Face LFQA Arrow objects."""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
from datetime import timezone
from email.utils import parsedate_to_datetime

from . import qa_history as base
from . import qa_more
from .catalog import RESULTS, load_json, save_json, sha256
from .common import RAW, SPLITS, read, uid, write

PREFIX = "older-qa/hf2020/"
ROOT = "https://storage.googleapis.com/huggingface-nlp/cache/datasets/eli5/LFQA_reddit/1.0.0/"
PARTS = ("train", "validation", "test")
META = "dataset_info.json"
REVISIONS = {
    META: ("1592577575288155", "qOhn8/+RSjEvLAf3rHllYQ=="),
    "eli5-train_eli5.arrow": ("1591973432823391", "1DpVb4IdcMJPsC+uInq96A=="),
    "eli5-validation_eli5.arrow": ("1591973484061149", "czp3OQUEx8+q836+Z09oAg=="),
    "eli5-test_eli5.arrow": ("1591973384196726", "mHhnfH8Sn44hWeZUMtcpIw=="),
}
EVIDENCE = base.SOURCES / "qa-cache.jsonl.gz"
EDITIONS = base.SOURCES / "qa-cache-files.json"
SUMMARY = RESULTS / "qa-cache.json"


def index():
    registry = base.identifiers()
    items = {}
    for name, (generation, _) in REVISIONS.items():
        item = registry[PREFIX + name]
        ts = parsedate_to_datetime(item["mtime"])
        if (
            item["url"] != ROOT + name
            or item["revision"] != generation
            or item["asof"] != ts.date().isoformat()
            or ts.year != 2020
            or ts.tzinfo != timezone.utc
            or int(ts.timestamp()) != int(generation) // 1_000_000
        ):
            raise ValueError("Changed ELI5 cache version")
        items[name] = item
    return items


def check_remote():
    """Check public object metadata only. No post identifiers or text in external requests."""
    import requests

    for name, item in index().items():
        with requests.get(item["url"], timeout=(20, 40), stream=True) as response:
            response.raise_for_status()
            fields = response.headers
            expected, digest = REVISIONS[name]
            received = re.search(r"md5=([^,\s]+)", fields.get("x-goog-hash", ""))
            if (
                fields["x-goog-generation"] != expected
                or fields["Last-Modified"] != item["mtime"]
                or int(fields["Content-Length"]) != item["size"]
                or not received
                or received[1] != digest
            ):
                raise ValueError("Public ELI5 object version has changed")
            print(name, item["mtime"], expected, flush=True)


def check_local(items):
    for name, item in items.items():
        with base.checked(item).open("rb") as f:
            digest = hashlib.md5(usedforsecurity=False)
            for chunk in iter(lambda: f.read(2**20), b""):
                digest.update(chunk)
            if digest.digest() != base64.b64decode(REVISIONS[name][1]):
                raise ValueError("Historical object does not match its storage checksum")


def compare(row, aid, title, answers):
    matches = [t for k, t in zip(answers["a_id"], answers["text"], strict=True) if k == aid]
    if len(matches) > 1:
        raise ValueError("Duplicate answer identifier")
    flags = base.lookup(row["context"], row["human"], title, matches)
    return dict(answer_id=bool(matches), match=flags)


def collect():
    import pyarrow as pa

    items = index()
    check_local(items)
    selected = {r["case"]: r for r in base.validated() if r["archive"] == "eli5"}
    primary = {}
    matched = {}
    for rec in read("work/qa.jsonl.gz"):
        if rec["lang"] != "en":
            continue
        qid, aid = rec["locator"].split("-")
        if uid("case", "open-qa", rec["source"], rec["locator"]) != rec["case"] or qid in primary:
            raise ValueError("Changed primary question")
        original = selected.pop(rec["case"])
        primary[qid] = aid, rec, original["source_part"]
        matched[rec["case"]] = dict(case=rec["case"], part=None, answer_id=False, match=None)
    if selected:
        raise ValueError("Primary text missing")
    files = base.identifiers()
    legacy = load_json(base.checked(files["older-qa/eli5.json"]))["LFQA_reddit"]
    current = load_json(RAW / items[META]["name"])
    allowed = load_json(base.checked(files[base.ENGLISH]))["explainlikeimfive"]
    inputs = {}
    unique = set()
    for part in PARTS:
        split = part + "_eli5"
        file = "eli5-" + split + ".arrow"
        spec = current["splits"][split]
        if spec != legacy["splits"][split] or spec["name"] != split:
            raise ValueError("Different recorded split")
        approved = set(allowed[part])
        n = 0
        with pa.memory_map(str(RAW / items[file]["name"])) as source:
            for batch in pa.ipc.open_stream(source):
                n += batch.num_rows
                for j, qid in enumerate(batch["q_id"].to_pylist()):
                    if qid not in approved or qid in unique:
                        raise ValueError("Unexpected or duplicate historical question")
                    unique.add(qid)
                    if qid not in primary:
                        continue
                    aid, row, target = primary[qid]
                    if target != part or batch["subreddit"][j].as_py() != "explainlikeimfive":
                        raise ValueError("Unexpected historical partition or forum")
                    marks = compare(row, aid, batch["title"][j].as_py(), batch["answers"][j].as_py())
                    matched[row["case"]].update(part=part, **marks)
        if n != spec["num_examples"]:
            raise ValueError("Changed Arrow row count")
        inputs[part] = dict(rows=n, questions_in_list=len(approved), absent=len(approved) - n)
        print(part, inputs[part], flush=True)
    save_json(
        EDITIONS,
        dict(
            splits=inputs,
            sources={
                k: dict(sha256=v["sha256"], generation=v["revision"], md5=REVISIONS[k][1])
                for k, v in items.items()
            },
        ),
    )
    write(EVIDENCE, [matched[k] for k in sorted(matched)])


def check_record(old, new):
    if (
        new.keys() != {"case", "part", "answer_id", "match"}
        or new["case"] != old["case"]
        or new["part"] not in (None, old["source_part"])
        or type(new["answer_id"]) is not bool
        or (new["part"] is None) != (new["match"] is None)
        or (new["part"] is None and new["answer_id"])
    ):
        raise ValueError("Inconsistent identifier checks")
    base.validate_flags(new["match"])
    if (
        not new["answer_id"]
        and new["match"]
        and (new["match"]["answer_equal"] or new["match"]["answer_alnum"])
    ):
        raise ValueError("Answer cannot match without a verified identifier")


def validated():
    data = load_json(EDITIONS)
    if data["sources"] != {
        k: dict(sha256=v["sha256"], generation=v["revision"], md5=REVISIONS[k][1]) for k, v in index().items()
    }:
        raise ValueError("ELI5 source revisions changed")
    if set(data["splits"]) != set(PARTS) or any(
        t["rows"] <= 0 or t["absent"] < 0 or t["questions_in_list"] != t["rows"] + t["absent"]
        for t in data["splits"].values()
    ):
        raise ValueError("Unexpected historical split coverage")
    observed = {}
    for r in read(EVIDENCE):
        if r["case"] in observed:
            raise ValueError("Duplicate record")
        observed[r["case"]] = r
    texts = qa_more.validated()
    for row in texts:
        if row["archive"] == "eli5":
            new = observed.pop(row["case"])
            check_record(row, new)
            row.update(cached=new["match"], answer_id=new["answer_id"])
        else:
            row.update(cached=None, answer_id=False)
    if observed:
        raise ValueError("Extra cached answer")
    return texts


def corroborated(row):
    return qa_more.union(row) or qa_more.success(row, "cached")


def counts(rows):
    english = [r for r in rows if r["archive"] == "eli5"]
    direct = [r for r in english if qa_more.success(r, "cached")]
    flags = [r["cached"] for r in english if r["cached"]]
    return dict(
        n=len(rows),
        english=len(english),
        located=len(flags),
        answer_id=sum(r["answer_id"] for r in english),
        cached=len(direct),
        previous=sum(map(qa_more.union, rows)),
        newly_confirmed=sum(not qa_more.union(r) for r in direct),
        total=sum(map(corroborated, rows)),
        remaining=sum(not corroborated(r) for r in rows),
        relaxed=sum(qa_more.success(r, "cached", "answer_alnum") for r in english),
        flags={k: sum(z[k] for z in flags) for k in base.FLAGS},
    )


def summary():
    texts = validated()
    coverage = {
        part: counts([r for r in texts if part == "all" or r["split"] == part]) for part in ("all", *SPLITS)
    }
    within = {
        p: counts([r for r in texts if r["archive"] == "eli5" and r["source_part"] == p]) for p in PARTS
    }
    print(coverage["all"], flush=True)
    save_json(
        SUMMARY,
        dict(
            evidence=sha256(EVIDENCE),
            revisions=sha256(EDITIONS),
            previous=sha256(qa_more.EVIDENCE),
            coverage=coverage,
            by_source=within,
            test=base.readings(texts, corroborated),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect", "verify-online", "summary"])
    {"collect": collect, "summary": summary, "verify-online": check_remote}[p.parse_args().stage]()
