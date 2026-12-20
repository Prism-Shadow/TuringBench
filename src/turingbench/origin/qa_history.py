"""Check the actual Q&A control, not just its question identifier, in earlier archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import parse_qs, urlsplit

from .catalog import RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import RAW, RELEASE, SPLITS, read, uid, write

SOURCES = RELEASE / "sources"
ANCHORS = SOURCES / "qa-anchors.jsonl.gz"
EDITIONS = SOURCES / "qa-editions.json"
SUMMARY = RESULTS / "qa-history.json"
FOLDER = RAW / "older-qa"
ENGLISH = "eli5/split.json"
CHECKS = {
    ENGLISH: (
        "eli5.json",
        "LFQA_reddit",
        "https://s3.amazonaws.com/datasets.huggingface.co/nlp/datasets/eli5/reddit_data_split.json",
    ),
    **{
        f"older-qa/eli5-{k}-kilt.jsonl": (
            "kilt_tasks.json",
            "eli5",
            f"http://dl.fbaipublicfiles.com/KILT/eli5-{k}-kilt.jsonl",
        )
        for k in ("train", "dev")
    },
}
CHINESE = {
    "baike2018qa.zip": ("baike_qa", "answer", ("train", "valid")),
    "webtext2019zh.zip": ("web_text_zh", "content", ("train", "valid", "testa")),
}
FIXED = {
    "eli5.json": "5f4c6e830f603830117877b8990a0e65a2386aa6",
    "kilt_tasks.json": "6af4d81c2f444848d6be66a0e3d646da405b9540",
    "brightmart.md": "c5abad7995d66e0e8eedc97480fdd5422382f76d",
}
FLAGS = ("title_equal", "title_in_query", "answer_equal", "answer_alnum")
LABELS = ("eli5", "baike", "webtext")


def key(t):
    return re.sub(r"[\W_]+", "", t.casefold())


def lookup(query, human, title, answers):
    from .qa import normalize_answer

    title = normalize_answer(title)
    items = [normalize_answer(t) for t in answers if t]
    if not key(human) or not key(query):
        raise ValueError("Empty primary record")
    return {
        "title_equal": title == query,
        "title_in_query": bool(key(title) and key(title) in key(query)),
        "answer_equal": human in items,
        "answer_alnum": any(key(v) == key(human) for v in items),
    }


def archive_name(source):
    if source.startswith("eli5/baike_qa_"):
        return "baike"
    if source.startswith("eli5/webtext_zh_"):
        return "webtext"
    if source in {f"eli5/{s}.json" for s in ("train", "test", "validation")}:
        return "eli5"
    raise ValueError("Unknown archive")


def identifiers():
    files = {
        r["name"]: r for r in read(SOURCES / "files.jsonl.gz") if r["name"].startswith(("older-qa/", "eli5/"))
    }
    for name, revision in FIXED.items():
        obj = files["older-qa/" + name]
        if obj["revision"] != revision or f"/{revision}/" not in obj["url"] or obj["asof"] >= "2022":
            raise ValueError("Changed historical metadata")
    return files


def checked(item):
    path = RAW / item["name"]
    if item["size"] != path.stat().st_size or item["sha256"] != sha256(path):
        raise ValueError("Wrong archive " + item["name"])
    return path


def english(files, selected):
    hashes = {}
    for name, (metadata, config, url) in CHECKS.items():
        info = files[name]
        register = load_json(checked(files["older-qa/" + metadata]))
        digest = register[config]["download_checksums"][url]
        if digest != {"num_bytes": info["size"], "checksum": info["sha256"]}:
            raise ValueError("File differs from pre-2022 digest")
        hashes[name] = dict(record=metadata, **digest)
        checked(info)
    partitions = load_json(RAW / ENGLISH)["explainlikeimfive"]
    partitions_by_id = {}
    for part, ids in partitions.items():
        for qid in selected.keys() & set(ids):
            if qid in partitions_by_id:
                raise ValueError("Repeated question in historical inventory")
            partitions_by_id[qid] = part
    if set(partitions_by_id) != selected.keys():
        raise ValueError("Unknown forum or question")
    hits = {}
    for part in ("train", "dev"):
        for rec in read(FOLDER / f"eli5-{part}-kilt.jsonl"):
            qid = rec["id"]
            if qid not in selected:
                continue
            if qid in hits:
                raise ValueError("Repeated KILT question")
            row = selected[qid]
            flags = lookup(
                row["context"], row["human"], rec["input"], [z.get("answer") for z in rec["output"]]
            )
            hits[qid] = (part, flags)
        print("KILT", part, len(hits), flush=True)
    out = {}
    for qid, row in selected.items():
        part, flags = hits.get(qid, (None, None))
        out[row["case"]] = dict(source_part=partitions_by_id[qid], archive_part=part, match=flags)
    return out, hashes


def member_data(handle, wanted, field):
    """Read bytes through EOF for ZIP checksum, and recover target rows by zero-based line."""
    digest = hashlib.sha256()
    selected = {}
    total = 0
    pending = b""
    n = 0
    for block in iter(lambda: handle.read(2**20), b""):
        total += len(block)
        digest.update(block)
        if len(selected) == len(wanted):
            continue
        lines = (pending + block).split(b"\n")
        pending = lines.pop()
        for raw in lines:
            if raw.strip():
                if n in wanted:
                    rec = json.loads(raw)
                    selected[n] = (rec["title"], [rec[field]])
                n += 1
    if pending.strip() and n in wanted and n not in selected:
        rec = json.loads(pending)
        selected[n] = (rec["title"], [rec[field]])
    if selected.keys() != wanted.keys():
        raise ValueError("Missing historical answer line")
    return selected, total, digest.hexdigest()


def members():
    for name, (prefix, field, parts) in CHINESE.items():
        for part in parts:
            entry = f"{prefix}_{part}.json"
            target = "eli5/" + entry.replace("web_text_", "webtext_")
            yield name, part, field, entry, target


def chinese(files, selected):
    readme = checked(files["older-qa/brightmart.md"]).read_text(encoding="utf-8")
    out, data = {}, {}
    for name in CHINESE:
        archive = files["older-qa/" + name]
        (file_id,) = parse_qs(urlsplit(archive["url"]).query)["id"]
        if file_id not in readme:
            raise ValueError("Missing original download link")
        with zipfile.ZipFile(checked(archive)) as z:
            for member, part, field, entry, target in members():
                if member != name:
                    continue
                info = z.getinfo(entry)
                when = datetime(*info.date_time).isoformat()
                if when >= "2022":
                    raise ValueError("Unexpected date")
                wanted = selected.pop(target, {})
                with z.open(info) as stream:
                    values, size, digest = member_data(stream, wanted, field)
                identical = size == files[target]["size"] and digest == files[target]["sha256"]
                data[target] = dict(
                    archive=name,
                    member=entry,
                    date=when,
                    size=size,
                    sha256=digest,
                    crc32=f"{info.CRC:08x}",
                    identical=identical,
                )
                for n, row in wanted.items():
                    flags = lookup(row["context"], row["human"], *values[n])
                    out[row["case"]] = dict(source_part=part, archive_part=part, match=flags)
                print(entry, len(wanted), "file match", identical, flush=True)
    if selected:
        raise ValueError("Unexpected Q&A file")
    return out, data


def collect():
    from .writing import features

    zh, en = defaultdict(dict), {}
    refs = {r["case"]: r for r in matrix("open-qa")}
    columns = schema("open-qa")["columns"]
    for r in read("work/qa.jsonl.gz"):
        ref = refs.pop(r["case"])
        src, loc = r["source"], r["locator"]
        if (
            uid("case", "open-qa", src, loc) != r["case"]
            or any(r[k] != ref[k] for k in ("source", "lang", "group", "split", "year"))
            or vector(columns, features(r["human"])) != ref["x"][0]
        ):
            raise ValueError("Mismatched control")
        if r["lang"] == "en":
            qid, aid = loc.split("-")
            if qid in en or not aid:
                raise ValueError("Duplicate question or missing answer")
            en[qid] = r
        elif r["lang"] == "zh" and int(loc) not in zh[src]:
            zh[src][int(loc)] = r
        else:
            raise ValueError("Unexpected locator")
    if refs:
        raise ValueError("Missing controls")
    files = identifiers()
    first, hashes = english(files, en)
    second, data = chinese(files, zh)
    save_json(EDITIONS, dict(registered=hashes, members=data))
    records = {**first, **second}
    out = []
    for row in matrix("open-qa"):
        out.append(
            dict(
                case=row["case"],
                split=row["split"],
                archive=archive_name(row["source"]),
                **records.pop(row["case"]),
            )
        )
    if records:
        raise ValueError("Extra controls")
    write(ANCHORS, out)
    print(
        "matched",
        Counter((r["archive"], r["archive_part"], r["match"] and r["match"]["answer_equal"]) for r in out),
        flush=True,
    )


def check_editions():
    data = load_json(EDITIONS)
    files = identifiers()
    expected = {}
    for name, (metadata, config, url) in CHECKS.items():
        item = files[name]
        expected[name] = dict(record=metadata, num_bytes=item["size"], checksum=item["sha256"])
    if data["registered"] != expected:
        raise ValueError("Different registered file")
    if set(data["members"]) != {t[-1] for t in members()}:
        raise ValueError("Changed list of members")
    for name, part, field, entry, target in members():
        item = data["members"][target]
        if (
            item["archive"] != name
            or item["member"] != entry
            or datetime.fromisoformat(item["date"]).year >= 2022
            or not re.fullmatch("[a-f0-9]{8}", item["crc32"])
            or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
            or item["identical"] is not all(files[target][k] == item[k] for k in ("size", "sha256"))
        ):
            raise ValueError("Inconsistent archived member")
    return data


def validate_one(item, ref):
    if (
        set(item) != {"case", "archive", "source_part", "archive_part", "match", "split"}
        or item["case"] != ref["case"]
        or item["split"] != ref["split"]
        or item["archive"] != archive_name(ref["source"])
    ):
        raise ValueError("Different sample")
    part, original, t = item["archive_part"], item["source_part"], item["match"]
    if item["archive"] == "eli5":
        if (
            ref["lang"] != "en"
            or original not in ("train", "test", "validation")
            or part not in ("train", "dev", None)
        ):
            raise ValueError("Wrong ELI5 edition")
    elif ref["lang"] != "zh" or not ref["source"].endswith("_" + original + ".json") or part != original:
        raise ValueError("Wrong Chinese edition")
    if (part is None) != (t is None):
        raise ValueError("Part and observation disagree")
    validate_flags(t)


def validate_flags(t):
    if t is None:
        return
    if (
        set(t) != set(FLAGS)
        or any(type(v) is not bool for v in t.values())
        or t["title_equal"]
        and not t["title_in_query"]
        or t["answer_equal"]
        and not t["answer_alnum"]
    ):
        raise ValueError("Inconsistent match flags")


def validated():
    check_editions()
    items = list(read(ANCHORS))
    refs = {r["case"]: r for r in matrix("open-qa")}
    for item in items:
        validate_one(item, refs.pop(item["case"]))
    if refs:
        raise ValueError("Missing Q&A controls")
    return items


def corroborated(row):
    z = row["match"]
    return bool(z and z["title_in_query"] and z["answer_equal"])


def count(items):
    present = [r["match"] for r in items if r["match"]]
    return dict(
        n=len(items),
        located=len(present),
        corroborated=sum(map(corroborated, items)),
        by_partition=dict(Counter(r["source_part"] + "/" + (r["archive_part"] or "missing") for r in items)),
        alnum=sum(t["title_in_query"] and t["answer_alnum"] for t in present),
        **{key: sum(t[key] for t in present) for key in FLAGS},
    )


def readings(items, criterion=corroborated):
    from .review_metrics import assess
    from .transfer_review import rows

    anchors = {r["case"]: r for r in items if r["split"] == "test"}
    sample = []
    for row in rows("held-open-qa"):
        if row["split"] != "test":
            continue
        anchor = anchors.pop(row["case"])
        scores = [row["scores"]["native"][src]["review"] for src in ("human", "ai")]
        sample.append((anchor, row["group"], scores))
    if anchors:
        raise ValueError("Missing test readings")
    output = {}
    for label in ("all", *LABELS):
        selected = [t for t in sample if label == "all" or t[0]["archive"] == label]
        result = {}
        for subset, value in (("all", None), ("corroborated", True), ("other", False)):
            group = [t for t in selected if value is None or criterion(t[0]) is value]
            if not group:
                continue
            p, high, decisions = zip(*(s for _, _, scores in group for s in scores))
            if len(set(high)) != 1:
                raise ValueError("Mixed thresholds")
            groups = [g for _, g, _ in group for _ in (0, 1)]
            stats, _ = assess([0, 1] * len(group), p, groups, high[0], decisions, 1000)
            result[subset] = dict(pairs=len(group), **stats)
        output[label] = result
    ref = load_json(RESULTS / "short-text" / "open-qa.json")["scores"]
    (base,) = (q for q in ref if (q["engine"], q["view"], q["split"]) == ("review", "native", "test"))
    for k in ("n", "groups", "auc", "issued_tpr", "issued_fpr", "brier", "accepted", "errors"):
        if abs(base[k] - output["all"]["all"][k]) > 1e-10:
            raise ValueError("Changed main evaluation")
    return output


def summary():
    items = validated()
    coverage = {}
    for label in ("all", *LABELS):
        subset = [r for r in items if label == "all" or r["archive"] == label]
        coverage[label] = {
            part: count([r for r in subset if part == "all" or r["split"] == part])
            for part in ("all", *SPLITS)
        }
        print(label, coverage[label]["all"], flush=True)
    save_json(
        SUMMARY,
        dict(
            matrix=schema("open-qa")["sha256"],
            anchors=sha256(ANCHORS),
            editions=sha256(EDITIONS),
            coverage=coverage,
            test=readings(items),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "summary"])
    args = parser.parse_args()
    (collect if args.stage == "collect" else summary)()
