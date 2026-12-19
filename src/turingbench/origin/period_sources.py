"""Check historical archive registries, uncompressed blog files and exact dialogue lines."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from zipfile import ZipFile

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, RELEASE, read, uid
from .fetch import AGENT, matches, repo_url

BASE = RESULTS / "period"
CHECKS = BASE / "archives.json"
DATES = RELEASE / "sources/archive-headers.json"
HF = {"ed.tgz": ("empathetic_dialogues", "default"), "mbpp.jsonl": ("mbpp", "full")}
WMT = ("wmt18.tgz", "wmt19.tgz", "wmt20.tgz")
SITES = ("ed.tgz", "keys.zip", "wiki.tgz", "cifar10.tar.gz", *WMT)
DOMAINS = {
    "ed.tgz": "empathy",
    "mbpp.jsonl": "python",
    **dict.fromkeys(WMT, "localization"),
    "blogs.zip": "personal-essay",
    "daily.zip": "disagreement",
}


def inventory():
    return {r["name"]: r for r in read(RELEASE / "sources/files.jsonl.gz")}


def checked(entries, name):
    path = RAW / name
    entry = entries[name]
    if name.startswith(("period/", "page-anchors/")) and not entry["asof"][:10] < "2022-01-01":
        raise ValueError("Post-cutoff comparison source")
    if not matches(path, entry):
        raise ValueError(f"Changed archive {name}")
    return path


def selected(name):
    # Apply all final filters before mapping back to the early-stage candidates.
    return {r["case"]: r["group"] for r in read(DATA / (DOMAINS[name] + ".jsonl.gz")) if r["source"] == name}


def wmt_digests(text):
    """Read historical checksums as text without loading third-party Python."""
    pattern = (
        r"'data': \['http://data\.statmt\.org/(wmt(?:18|19|20))/translation-task/test\.tgz'\],\s*"
        r"(?:'description': [^\n]+\n\s*)?'md5': \['([a-f0-9]{32})'\]"
    )
    pairs = re.findall(pattern, text)
    out = {}
    for key, value in pairs:
        if out.setdefault(key + ".tgz", value) != value:
            raise ValueError("Contradictory archive digests")
    if set(out) != set(WMT):
        raise ValueError("Expected old checksums for three WMT archives")
    return out


def pinned(entries):
    results = {}
    for name, (data, subset) in HF.items():
        label = "period/" + data + ".json"
        old = load_json(checked(entries, label))[subset]["download_checksums"]
        ((_, item),) = old.items()
        path = checked(entries, name)
        if (sha256(path), path.stat().st_size) != (item["checksum"], item["num_bytes"]):
            raise ValueError("Archive does not match historical registry")
        results[name] = dict(
            proof=label, sha256=item["checksum"], size=item["num_bytes"], pairs=len(selected(name))
        )
    label = "period/sacrebleu.py.txt"
    for name, md5 in wmt_digests(checked(entries, label).read_text(encoding="utf-8")).items():
        with checked(entries, name).open("rb") as f:
            actual = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
        if actual != md5:
            raise ValueError("WMT digest mismatch")
        results[name] = dict(proof=label, md5=md5, pairs=len(selected(name)))
    return results


def blog_files(entries):
    label = "period/blogs-2019.zip"
    group_ids = set(selected("blogs.zip").values())
    outcomes = Counter()
    with ZipFile(checked(entries, "blogs.zip")) as source, ZipFile(checked(entries, label)) as other:
        if other.comment.decode("ascii") != entries[label]["revision"]:
            raise ValueError("Unexpected blog commit")
        names = {}
        for name in source.namelist():
            if name.endswith(".xml") and int(name.split(".")[2]) >= 18:
                group = uid("group", "blog:" + name.split(".")[0])
                if group in group_ids and names.setdefault(group, name) != name:
                    raise ValueError("Ambiguous author file")
        historical = {}
        for name in other.namelist():
            if name.endswith(".xml") and historical.setdefault(Path(name).name, name) != name:
                raise ValueError("Ambiguous archived file")
        for g in sorted(group_ids):
            name = names[g]
            key = Path(name).name
            if key not in historical:
                outcomes["missing"] += 1
                continue
            a, b = source.read(name), other.read(historical[key])
            kind = (
                "identical"
                if a == b
                else ("line_breaks" if a.splitlines() == b.splitlines() else "different")
            )
            outcomes[kind] += 1
    if len(group_ids) != len(selected("blogs.zip")):
        raise ValueError("Expected one case per author")
    return dict(proof=label, pairs=len(group_ids), files=outcomes)


def dialogues(entries):
    label = "period/daily.txt"
    archive = checked(entries, label).read_text(encoding="utf-8")
    seen = set(archive.splitlines())
    with ZipFile(checked(entries, "daily.zip")) as z:
        body = z.read("train/dialogues_train.txt").decode("utf-8")
    lines = body.splitlines()
    lookup = selected("daily.zip")
    used = []
    for r in read("work/text-cases.jsonl.gz"):
        if r["case"] not in lookup:
            continue
        i = int(r["locator"].split("/")[0])
        if (
            r["source"] != "daily.zip"
            or not 0 <= i < len(lines)
            or r["group"] != lookup.pop(r["case"])
            or r["group"] != uid("group", "daily:" + str(i))
        ):
            raise ValueError("Wrong dialogue locator")
        used.append(i)
    if lookup or len(set(used)) != len(used):
        raise ValueError("Incomplete dialogue mapping")
    return dict(
        proof=label,
        pairs=len(used),
        full_train=len(lines),
        line_matches=sum(x in seen for x in lines),
        selected_matches=sum(lines[i] in seen for i in used),
        comparison_lines=len(archive.splitlines()),
    )


def collect():
    entries = inventory()
    result = dict(registries=pinned(entries), blogs=blog_files(entries), daily=dialogues(entries))
    save_json(CHECKS, result)
    print(result, flush=True)


def servers():
    """Optional independent observation. HTTP modification times are weak metadata."""
    import requests

    entries = inventory()
    out = {}
    for name in SITES:
        url = repo_url(entries[name])
        with requests.get(
            url, stream=True, timeout=(15, 40), headers={"User-Agent": AGENT, "Accept-Encoding": "identity"}
        ) as r:
            r.raise_for_status()
            if not r.url.startswith("https://") or r.status_code != 200:
                raise ValueError("Expected public archive response")
            stamp = parsedate_to_datetime(r.headers["Last-Modified"]).astimezone(timezone.utc)
            if stamp.year >= 2022 or (
                "Content-Length" in r.headers and int(r.headers["Content-Length"]) != entries[name]["size"]
            ):
                raise ValueError(f"Archived resource changed for {name}")
            out[name] = dict(modified=stamp.isoformat(), length_reported="Content-Length" in r.headers)
            print(name, out[name], flush=True)
    return out


def validated(entries=None):
    obj = load_json(CHECKS)
    entries = entries or inventory()
    records = obj["registries"]
    if set(records) != set(HF) | set(WMT):
        raise ValueError("Incomplete source registry")
    sizes = {name: len(selected(name)) for name in DOMAINS}
    for name, v in records.items():
        if name in HF and (v["sha256"], v["size"]) != (entries[name]["sha256"], entries[name]["size"]):
            raise ValueError("Archive fingerprint changed")
        if name in WMT and not re.fullmatch("[a-f0-9]{32}", v["md5"]):
            raise ValueError("Invalid WMT registry")
        if sizes[name] != v["pairs"]:
            raise ValueError("Unexpected domain size")
    daily = obj["daily"]
    blogs = obj["blogs"]
    for item in [daily, blogs, *records.values()]:
        proof = entries[item["proof"]]
        if not proof["asof"] < "2022" or not re.fullmatch("[a-f0-9]{40}", proof["revision"]):
            raise ValueError("Invalid repository evidence")
    if not (
        sizes["daily.zip"]
        == daily["pairs"]
        == daily["selected_matches"]
        <= daily["line_matches"]
        <= daily["full_train"]
        and sizes["blogs.zip"]
        == blogs["pairs"]
        == blogs["files"]["identical"]
        == sum(blogs["files"].values())
    ):
        raise ValueError("Some selected items were missing from old copies")
    stamps = load_json(DATES)
    if set(stamps) != set(SITES) or any(r["modified"] >= "2022" for r in stamps.values()):
        raise ValueError("Incomplete modification times")
    return sizes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["collect", "servers", "verify-online", "summary"])
    mode = p.parse_args().step
    if mode == "collect":
        collect()
    elif mode == "servers":
        save_json(DATES, servers())
    elif mode == "verify-online":
        if servers() != load_json(DATES):
            raise ValueError("HTTP archive metadata changed")
    else:
        print(validated())
