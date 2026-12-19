"""Additional pre-cutoff ELI5 text checks. Never export the original post identifiers or bodies."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

from . import qa_history as base
from .catalog import RESULTS, load_json, save_json, sha256
from .common import SPLITS, read, uid, write

CAT = "093eeaab7ab9fb382ad695335243e6ded893fb27"
EMBEDDING = "f0952284922903339c620681b8506e31884c63b4"
SBERT = "eli5_question_answer.jsonl.gz"
PARTS = ("train", "test", "validation-1", "validation-2")
NAME = "older-qa/categories/"
EVIDENCE = base.SOURCES / "qa-additional.jsonl.gz"
REVISIONS = base.SOURCES / "qa-revisions.json"
SUMMARY = RESULTS / "qa-additional.json"
STAGES = ("first", "embedding", "category", "monthly", "tag_removed")


def declarations():
    for k in PARTS:
        yield f"dataset/eli5-category-{k}.json.gz"
    for kind in ("q", "a"):
        for year in (2017, 2018, 2019):
            for month in range(1, 8 if year == 2019 else 13):
                yield f"preprocess_data/{kind}/reddit-{kind}-{year}-{month}.json"


def inventory():
    registry = base.identifiers()
    items = {}
    for path in declarations():
        v = registry[NAME + path]
        url = f"https://raw.githubusercontent.com/CeleritasML/eli5c/{CAT}/data_creation/{path}"
        if v["url"] != url or v["revision"] != CAT or v["asof"] != "2021-12-04":
            raise ValueError("Unexpected category file")
        items[path] = v
    embed = {}
    for name, endpoint in (("embedding.lfs", "raw"), (SBERT, "resolve")):
        v = registry["older-qa/" + name]
        url = f"https://huggingface.co/datasets/sentence-transformers/embedding-training-data/{endpoint}/{EMBEDDING}/{SBERT}"
        if v["url"] != url or v["revision"] != EMBEDDING or v["asof"] != "2021-10-17":
            raise ValueError("Changed embedding data")
        embed[name] = v
    return items, embed


def obtain():
    items, embed = inventory()
    paths = {}
    hashes = {}
    for path, v in items.items():
        p = base.checked(v)
        paths[path] = p
        h = hashlib.sha1(f"blob {v['size']}\0".encode("ascii"))
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        hashes[path] = h.hexdigest()
    lfs = base.checked(embed["embedding.lfs"]).read_text(encoding="ascii").splitlines()
    data = embed[SBERT]
    if lfs != [
        "version https://git-lfs.github.com/spec/v1",
        "oid sha256:" + data["sha256"],
        f"size {data['size']}",
    ]:
        raise ValueError("Different Git LFS data")
    return paths, base.checked(data), dict(git=CAT, blobs=hashes, embedding=EMBEDDING, sha256=data["sha256"])


def embedding(path, rows):
    from .qa import normalize_answer

    answers = defaultdict(list)
    for aid, r in rows.values():
        answers[base.key(r["human"])].append(r)
    hits = {}
    for n, (title, answer) in enumerate(read(path), 1):
        for r in answers.get(base.key(normalize_answer(answer)), ()):
            flags = base.lookup(r["context"], r["human"], title, [answer])
            if flags["title_in_query"] and flags["answer_alnum"]:
                prev = hits.get(r["case"])
                if not prev or flags["answer_equal"]:
                    hits[r["case"]] = flags
    return hits, n


def categories(paths, rows):
    hits = {}
    sizes = {}
    for part in PARTS:
        path = paths[f"dataset/eli5-category-{part}.json.gz"]
        with gzip.open(path, "rt", encoding="utf8") as f:
            data = json.load(f)
        sizes[part] = len(data)
        for item in data:
            pair = rows.get(item["q_id"])
            if not pair:
                continue
            wanted, r = pair
            listed = item["answers"]
            ans = [v for k, v in zip(listed["a_id"], listed["text"], strict=True) if k == wanted]
            if len(ans) > 1 or r["case"] in hits:
                raise ValueError("Duplicate in category release")
            hits[r["case"]] = base.lookup(r["context"], r["human"], item["title"], ans)
        del data
    return hits, sizes


def remove_tag(title):
    # The 2021 release normalizes the forum tag before publication. Remove at most one leading tag.
    return re.sub(r"\A[\[(]?\s?eli[5f](?!\w)\s?[\])]?[,:]?", "", title.strip(), count=1, flags=re.I).strip()


def monthly(paths, rows):
    titles = {}
    answers = {}
    years = {}
    for key, path in paths.items():
        if not key.startswith("preprocess_data/"):
            continue
        is_question = key.startswith("preprocess_data/q/")
        for record in read(path):
            qid = record["id"] if is_question else record["link_id"].removeprefix("t3_")
            if qid not in rows:
                continue
            aid, r = rows[qid]
            if not is_question and record["id"] != aid:
                continue
            year = datetime.fromtimestamp(int(record["created_utc"]), timezone.utc).year
            if not 2017 <= year <= 2019:
                raise ValueError("Unexpected post date")
            if is_question:
                if qid in titles:
                    raise ValueError("Repeated title")
                titles[qid] = record["title"]
            else:
                if qid in answers:
                    raise ValueError("Repeated answer")
                answers[qid] = record["body"]
                years[r["case"]] = year
    hits = {}
    without_tag = {}
    for qid in titles.keys() | answers.keys():
        aid, r = rows[qid]
        hits[r["case"]] = base.lookup(r["context"], r["human"], titles.get(qid, ""), [answers.get(qid)])
        without_tag[r["case"]] = base.lookup(
            r["context"], r["human"], remove_tag(titles.get(qid, "")), [answers.get(qid)]
        )
    return hits, years, without_tag


def collect():
    anchors = {r["case"] for r in base.validated() if r["archive"] == "eli5"}
    english = {}
    for r in read("work/qa.jsonl.gz"):
        if r["lang"] != "en":
            continue
        qid, aid = r["locator"].split("-")
        if uid("case", "open-qa", r["source"], r["locator"]) != r["case"] or qid in english:
            raise ValueError("Changed locator")
        anchors.remove(r["case"])
        english[qid] = (aid, r)
    if anchors:
        raise ValueError("Missing observations")
    paths, sbert, versions = obtain()
    cat, versions["categories"] = categories(paths, english)
    print("category", len(cat), flush=True)
    log, years, tags = monthly(paths, english)
    versions["posts_by_year"] = dict(Counter(map(str, years.values())))
    print("monthly", len(log), versions["posts_by_year"], flush=True)
    matches, versions["pairs"] = embedding(sbert, english)
    save_json(REVISIONS, versions)
    rows = []
    for k in sorted(r["case"] for aid, r in english.values()):
        rows.append(
            dict(
                case=k,
                category=cat.get(k),
                monthly=log.get(k),
                tag_removed=tags.get(k),
                embedding=matches.get(k),
            )
        )
    write(EVIDENCE, rows)
    print("embedding", len(matches), flush=True)


def validated():
    versions = load_json(REVISIONS)
    items, embed = inventory()
    if (
        versions["git"] != CAT
        or versions["embedding"] != EMBEDDING
        or versions["sha256"] != embed[SBERT]["sha256"]
        or versions["blobs"].keys() != items.keys()
        or not all(re.fullmatch("[a-f0-9]{40}", v) for v in versions["blobs"].values())
    ):
        raise ValueError("Mismatched historical revisions")
    extra = {}
    for row in read(EVIDENCE):
        if set(row) != {"case", *STAGES[1:]} or row["case"] in extra:
            raise ValueError("Invalid additional evidence")
        for stage in STAGES[1:]:
            base.validate_flags(row[stage])
        extra[row["case"]] = row
    out = []
    for t in base.validated():
        if t["archive"] == "eli5":
            add = extra.pop(t["case"])
        else:
            add = dict.fromkeys(STAGES[1:])
        out.append({**t, "first": t["match"], **add})
    if extra:
        raise ValueError("Unexpected case")
    return out


def success(row, stage, field="answer_equal"):
    flags = row[stage]
    return bool(flags and flags["title_in_query"] and flags[field])


def union(row):
    return any(success(row, k) for k in STAGES)


def counts(rows, field):
    done = set()
    results = {}
    for stage in STAGES:
        current = {r["case"] for r in rows if success(r, stage, field)}
        flags = [r[stage] for r in rows if r[stage]]
        added = current - done
        done.update(current)
        results[stage] = dict(
            paired=len(current),
            added=len(added),
            cumulative=len(done),
            flags={k: sum(t[k] for t in flags) for k in base.FLAGS},
        )
    return dict(n=len(rows), stages=results, verified=len(done), remaining=len(rows) - len(done))


def summary():
    items = validated()
    result = {}
    for field in ("answer_equal", "answer_alnum"):
        result[field] = {}
        for label in ("all", "eli5"):
            subset = [r for r in items if label == "all" or r["archive"] == label]
            result[field][label] = {
                scope: counts([r for r in subset if scope == "all" or r["split"] == scope], field)
                for scope in ("all", *SPLITS)
            }
        z = result[field]["all"]["all"]
        print(
            field,
            z["verified"],
            z["remaining"],
            {k: (v["paired"], v["added"]) for k, v in z["stages"].items()},
            flush=True,
        )
    save_json(
        SUMMARY,
        dict(
            anchors=sha256(base.ANCHORS),
            more=sha256(EVIDENCE),
            revisions=sha256(REVISIONS),
            coverage=result,
            test=base.readings(items, union),
        ),
    )


def verify_online():
    """Optional public revision checks, without routing the sample identifiers to any service."""
    import subprocess

    import requests

    validated()
    files, embed = inventory()
    info = load_json(REVISIONS)
    url = "repos/CeleritasML/eli5c/git/"

    def github(suffix):
        return json.loads(
            subprocess.check_output(["gh", "api", "--hostname", "github.com", url + suffix], timeout=70)
        )

    record = github("commits/" + CAT)
    if record["sha"] != CAT or record["committer"]["date"] != "2021-12-04T06:47:31Z":
        raise ValueError("Different historical commit")
    tree = github("trees/" + record["tree"]["sha"] + "?recursive=1")
    if tree["truncated"]:
        raise ValueError("Missing historical entries")
    versions = {r["path"]: (r["sha"], r["size"]) for r in tree["tree"] if r["type"] == "blob"}
    for key, item in files.items():
        if versions["data_creation/" + key] != (info["blobs"][key], item["size"]):
            raise ValueError("Inconsistent Git tree")
    base_url = "https://huggingface.co/api/datasets/sentence-transformers/embedding-training-data/commits/"
    response = requests.get(base_url + EMBEDDING, timeout=(15, 60))
    response.raise_for_status()
    version = response.json()[0]
    if version["id"] != EMBEDDING or version["date"][:10] != "2021-10-17":
        raise ValueError("Unexpected release date")
    pointer = requests.get(embed["embedding.lfs"]["url"], timeout=(15, 60))
    pointer.raise_for_status()
    if (
        hashlib.sha256(pointer.content).hexdigest() != embed["embedding.lfs"]["sha256"]
        or info["sha256"] not in pointer.text
    ):
        raise ValueError("Changed content hash")
    print("verified", len(files), "Git blobs and one Git LFS object ID", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "summary", "verify-online"])
    args = parser.parse_args()
    {"collect": collect, "summary": summary, "verify-online": verify_online}[args.stage]()
