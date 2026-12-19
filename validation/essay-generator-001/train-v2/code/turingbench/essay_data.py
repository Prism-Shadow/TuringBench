"""Explicit-source essay collection, shared presentation and anonymous task export."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit, quote
from urllib.request import Request, urlopen

from .io import Invalid, digest, local_file, read, sha256, write

COLLECTION = Path("03_curation/collections/essay-next-001")
HOSTS = {"www.chinawriter.com.cn", "zh.wikisource.org"}
EXCLUDED_TITLES = {"背影", "落花生", "荷塘月色", "匆匆", "故都的秋", "从百草园到三味书屋"}
METRIC = "NFC then count characters for which str.isalnum() is True"


def count(text: str) -> int:
    return sum(c.isalnum() for c in unicodedata.normalize("NFC", text))


def bounds(text: str) -> dict:
    n = count(text)
    return {"metric": METRIC, "reference_body_count": n,
            "minimum": math.ceil(n * .9), "maximum": math.floor(n * 1.1),
            "tolerance": .1, "status": "frozen_before_generation",
            "title_and_byline_counted": False, "body_subheadings_counted": True}


def present(text: str) -> str:
    # Applies to both classes; never rewrite vocabulary, punctuation or sentence style.
    from importlib.metadata import version
    from opencc import OpenCC
    if version("opencc-python-reimplemented") != "0.1.7":
        raise Invalid("Install pinned OpenCC 0.1.7 for reproducible presentation")
    text = OpenCC("t2s").convert(unicodedata.normalize("NFC", text))
    text = text.replace("【疑有誤】", "").replace("【疑有误】", "")
    return "\n\n".join(p.strip() for p in re.split(r"\r?\n", text) if p.strip())


def extract(raw: bytes, recipe: dict) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw, "html.parser")
    container = soup.select_one(recipe["page_selector"])
    if container is None:
        raise Invalid("Body selector missing; do not silently use the whole page")
    ps = [p.get_text(strip=True) for p in container.select("p") if p.get_text(strip=True)]
    start, stop = recipe["paragraph_start_zero_based"], recipe["paragraph_stop_exclusive"]
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(ps):
        raise Invalid("Invalid paragraph boundaries")
    return "\n\n".join(ps[start:stop])


def checked_url(url: str) -> str:
    u = urlsplit(url)
    if u.scheme != "https" or u.hostname not in HOSTS or u.username or u.password or u.port not in (None, 443):
        raise Invalid("Source must be an explicitly supported public HTTPS host")
    return quote(url, safe=":/?&=#%+@")


def fetch(record: dict, cache: Path) -> Path:
    """One bounded request; redirects must remain on the supported public hosts."""
    from urllib.request import HTTPRedirectHandler, build_opener
    class Redirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            checked_url(newurl)
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    cache.mkdir(parents=True, exist_ok=True)
    filename = record["cache_filename"]
    if Path(filename).name != filename or not filename.endswith(".html") or ":" in filename or "\\" in filename:
        raise Invalid("Invalid cache filename")
    target = cache / filename
    if target.exists():
        raise Invalid("Snapshot exists; keep the recorded version or use a new cache directory")
    req = Request(checked_url(record["source"]["url"]), headers={"User-Agent": "TuringBench-research/0.2"})
    with build_opener(Redirect()).open(req, timeout=35) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise Invalid("Source exceeds 2 MB")
    body = extract(raw, record["reference_scope"])
    if hashlib.sha256(body.encode()).hexdigest() != record["reference_scope"]["body_sha256"]:
        raise Invalid("Body changed; review a new source revision, do not update frozen hashes automatically")
    target.write_bytes(raw)
    write(target.with_suffix(".refetch.json"), {"source_url":record["source"]["url"],
          "record_digest":digest(record), "snapshot_sha256":sha256(target),
          "body_sha256":record["reference_scope"]["body_sha256"],
          "note":"Fresh HTML may differ in navigation/metadata; body must match frozen content."})
    return target


def generator_input(record: dict) -> dict:
    b = record["brief"]
    length = record["common_conditions"]["length"]
    payload = {"instruction": "依据共同条件和素材独立写一篇散文。只输出正文，不要标题、署名、来源说明或创作解释。用简体中文。",
               "narrative_period": b["narrative_period"], "recollection_period": b["recollection_period"],
               "point_of_view": b["point_of_view"], "materials": b["materials"],
               "length": {k: length[k] for k in ("metric", "minimum", "maximum")},
               "material_scope": "材料中的私人经历是本次叙述设定，不代表已获独立史实证明。可调整组织方式，不添加未经材料支持的精确史实或当代设施。"}
    serialized = str(payload)
    title = record["source"]["title"]
    forbidden = [record["source"]["author"], record["source"]["url"], record["id"], "《" + title + "》"]
    if len(title) >= 4:
        forbidden.append(title)
    if any(x and x in serialized for x in forbidden):
        raise Invalid("Generator brief leaks source title/author/URL/ID")
    if "http://" in serialized or "https://" in serialized:
        raise Invalid("Generator cannot receive source links")
    return payload


def load(root: Path, *, cache: Path | None = None) -> list[dict]:
    paths = read(root / COLLECTION / "record-index.json")
    if not isinstance(paths, list) or not paths or len(set(paths)) != len(paths):
        raise Invalid("Nonempty unique record index required")
    records, ids, hashes, groups = [], set(), set(), {}
    for name in paths:
        path = local_file(root, name)
        r = read(path)
        if r["schema_version"] != "essay-source-candidate/3" or r["collection"] != "essay-next-001":
            raise Invalid("Unexpected essay corpus schema/collection")
        if r["id"] in ids or r["reference_scope"]["body_sha256"] in hashes:
            raise Invalid("Duplicate work or body")
        ids.add(r["id"]); hashes.add(r["reference_scope"]["body_sha256"])
        if r["source"]["title"] in EXCLUDED_TITLES:
            raise Invalid("Recognizable classic is excluded from the new cohort")
        checked_url(r["source"]["url"])
        if r["formal_benchmark_eligible"] or r["review_state"] != "ai_screened_pending_human":
            raise Invalid("This collection is a candidate corpus; accepted human review needs a separate promotion")
        split = r["split"]
        group = r["source"]["source_group"]
        if split not in {"train", "validation", "test"} or groups.setdefault(group, split) != split:
            raise Invalid("Author/source group crosses splits")
        if not isinstance(r["brief"]["materials"], list) or len(r["brief"]["materials"]) < 3:
            raise Invalid("At least three grounded material notes required")
        generator_input(r)
        if sha256(local_file(root, r["common_conditions"]["prompt_path"])) != r["prompt_sha256"]:
            raise Invalid("Prompt file changed after curation")
        if digest(generator_input(r)) != r["generator_input_sha256"]:
            raise Invalid("Anonymous brief changed")
        if cache is not None:
            rawpath = local_file(cache, r["cache_filename"])
            if sha256(rawpath) != r["source"]["snapshot_sha256"]:
                proof = read(rawpath.with_suffix(".refetch.json"))
                if proof.get("snapshot_sha256") != sha256(rawpath) or proof.get("record_digest") != digest(r):
                    raise Invalid("Snapshot hash mismatch without a valid body-matching refetch receipt")
            body = extract(rawpath.read_bytes(), r["reference_scope"])
            if hashlib.sha256(body.encode()).hexdigest() != r["reference_scope"]["body_sha256"]:
                raise Invalid("Source body hash mismatch")
            normalized = present(body)
            if hashlib.sha256(normalized.encode()).hexdigest() != r["presentation_sha256"]:
                raise Invalid("Presentation hash mismatch")
            expected = bounds(normalized)
            if r["common_conditions"]["length"] != expected:
                raise Invalid("Word count or frozen length bounds differ")
            r = dict(r, reference_text=normalized)
        records.append(r)
    return records
