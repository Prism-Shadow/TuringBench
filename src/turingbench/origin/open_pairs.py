"""An inspectable subset of technical continuations and paired static chart renders.

This is a subset of the original observations. Never add these counts to the main totals.
Publications without a supported notice or containing separate credits are excluded.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

from .catalog import (
    DATA,
    RELEASE,
    RESULTS,
    load_json,
    matrix,
    save_json,
    schema,
    sha256,
    vector,
)
from .common import RAW, read, write
from .generate import prompt
from .readable import clean_set
from .writing import features

ROOT = DATA / "readable"
NOTICES = ROOT / "notices"
TECH = ROOT / "technical.jsonl.gz"
CHARTS = ROOT / "charts.jsonl"
INFO = RESULTS / "inspectable.json"
TEXTS = ("technical-blog", "architecture")
ARCHIVES = {
    "peps.zip": ("python/peps", "PD declaration", None),
    "go.zip": (
        "golang/website",
        "CC-BY-3.0 (https://creativecommons.org/licenses/by/3.0/) and code BSD-3-Clause",
        "LICENSE",
    ),
    "rustblog.zip": ("rust-lang/blog.rust-lang.org", "MIT", "LICENSE-MIT"),
    "swift.zip": ("swiftlang/swift-evolution", "Apache-2.0", "LICENSE.txt"),
    "vl.zip": ("vega/vega-lite", "BSD-3-Clause", "LICENSE"),
}
PD = re.compile(r"(?mi)^this document has been placed (?:in|into) the public domain\.\s*$")
EXCEPTIONS = re.compile(
    r"(?i)all rights reserved|reprinted|republished|courtesy of|used by permission|separate licen[cs]e|third.party copyright|©"
)
EXCLUDE = re.compile(
    r"(?i)\b(?:licen[sc](?:e|ing)|copyright|hack\w*|vulnerab\w*|secur\w*|permission|attacker|crypto\w*|encryption|injection|malicious|adversary|rootkit|ransom\w*|exploit\w*|authentication|secret|credential\w*|buffer overflow)\b|(?<!\w)@\w|(?:\d{1,3}\.){3}\d{1,3}"
)
CHANGE = "Excerpted and normalized. Markup, links and formatting may be removed. The generated continuation is separate."


def metadata():
    rows = {v["name"]: v for v in read(RELEASE / "sources/files.jsonl.gz") if v["name"] in ARCHIVES}
    for name, (project, _, _) in ARCHIVES.items():
        r = rows[name]
        if (
            r["collection"] != project
            or not re.fullmatch("[0-9a-f]{40}", r["revision"])
            or r["asof"] >= "2022"
        ):
            raise ValueError("Unrecognized edition")
    return rows


def source_url(info, path):
    return f"https://github.com/{info['collection']}/blob/{info['revision']}/{quote(path, safe='/')}"


def notice_path(name):
    return NOTICES / (name[:-4] + ".txt")


def notices():
    NOTICES.mkdir(exist_ok=True, parents=True)
    for name, (_, _, license_file) in ARCHIVES.items():
        if not license_file:
            continue
        with ZipFile(RAW / name) as z:
            doc = z.read(z.namelist()[0] + license_file).decode("utf-8").replace("\r\n", "\n")
            if name == "go.zip":
                declaration = z.read(z.namelist()[0] + "_content/copyright.md").decode("utf-8")
                if "https://creativecommons.org/licenses/by/3.0/" not in declaration:
                    raise ValueError("Unexpected Go content licence")
            notice_path(name).write_text(doc, encoding="utf-8", newline="\n")


def credit(name, doc):
    if EXCEPTIONS.search(doc):
        return
    if name == "peps.zip":
        if PD.search(doc):
            return "Python Enhancement Proposals, authors credited in the linked source"
    elif name == "swift.zip":
        return "Swift Evolution contributors, authors credited in the linked proposal"
    elif name == "rustblog.zip":
        return "The Rust Project contributors, authors credited in the linked post"
    elif name == "go.zip":
        by = re.search(r"(?ms)^by:(.*?)(?=\n[\w-]+:|\n---)", doc[:1500])
        if by:
            names = [s.strip().removeprefix("- ").strip("'\"") for s in by[1].splitlines() if s.strip()]
            if names and not any(re.search(r"@|https?://|[<>]", n) for n in names):
                return "The Go Authors, " + ", ".join(names)


def suitable(r):
    return clean_set(r) and all(not EXCLUDE.search(r[k]) for k in ("context", "human", "ai"))


def technical():
    info = metadata()
    with ExitStack() as stack:
        files = {k: stack.enter_context(ZipFile(RAW / k)) for k in ARCHIVES if k != "vl.zip"}
        for r in read("work/text.jsonl.gz"):
            name = r["source"]
            if name not in files or r["domain"] not in TEXTS or not suitable(r):
                continue
            z = files[name]
            path, loc = r["locator"].rsplit("#", 1)
            doc = z.read(z.namelist()[0] + path).decode("utf-8", errors="replace")
            who = credit(name, doc)
            if not who:
                continue
            item = {
                k: r[k]
                for k in (
                    "case",
                    "group",
                    "split",
                    "lang",
                    "year",
                    "domain",
                    "model",
                    "context",
                    "human",
                    "ai",
                    "source",
                )
            }
            yield dict(
                **item,
                loc=loc,
                title=Path(path).stem,
                credit=who,
                url=source_url(info[name], path),
                license=ARCHIVES[name][1],
                change=CHANGE,
                prompt=prompt(r)[0],
                clipped=r["flags"]["ai_clipped"],
            )


def chart_cases():
    from . import charts

    folder = ROOT / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    raw = {r["case"]: r for r in read("work/chart.jsonl.gz") if r["source"] == "vl.zip"}
    source = metadata()["vl.zip"]
    with ZipFile(RAW / "vl.zip") as z:
        for r in read(charts.CASES):
            if r["case"] not in raw or r["transforms_removed"]:
                continue
            f = z.infolist()[int(r["locator"])]
            spec = json.loads(z.read(f))
            if not isinstance(spec["data"].get("values"), list):
                continue
            view = r["view"]
            if any(re.search("name|student", k, re.I) for k in view["data"][0]):
                continue
            path = f.filename.split("/", 1)[1]
            row = raw[r["case"]]
            item = {k: r[k] for k in ("case", "group", "split", "year")}
            images = {}
            for tag in ("human", "ai"):
                image = folder / f"{r['case']}-{tag}.png"
                image.write_bytes(Path(row[tag]).read_bytes())
                images[tag] = dict(
                    file=image.relative_to(ROOT).as_posix(), style=row["styles"][tag], sha256=sha256(image)
                )
            yield dict(
                **item,
                images=images,
                domain="data-viz",
                model=row["model"],
                data=view["data"],
                axes=view["axes"],
                prompt=r["instruction"],
                title=Path(path).stem,
                url=source_url(source, path),
                license=ARCHIVES["vl.zip"][1],
                credit="Copyright (c) 2015, University of Washington Interactive Data Lab.",
                change="Simplified static reconstruction. Both renders use the same fields and observations. See GRAPHICS_PLAN.md.",
            )


def audit(pixels=False):
    info = metadata()
    originals = {r["case"]: r for d in TEXTS for r in matrix(d)}
    columns = {d: schema(d)["columns"] for d in TEXTS}
    totals, editions, groups, splits = Counter(), set(), set(), Counter()
    for v in read(TECH):
        d = v["domain"]
        original = originals.pop(v["case"])
        k = v["source"]
        if k not in ARCHIVES or k == "vl.zip" or not v["credit"] or not suitable(v):
            raise ValueError("Unexpected technical text")
        if (
            not v["url"].startswith(source_url(info[k], ""))
            or v["license"] != ARCHIVES[k][1]
            or v["change"] != CHANGE
        ):
            raise ValueError("Unexpected credit or origin")
        if not all(original[t] == v[t] for t in ("lang", "split", "group", "year", "source", "model")):
            raise ValueError("Different sample")
        if (
            prompt(dict(v, task="continue"))[0] != v["prompt"]
            or original["audit"]["ai_clipped"] != v["clipped"]
        ):
            raise ValueError("Unexpected prompt")
        if [vector(columns[d], features(v[side])) for side in ("human", "ai")] != original["x"]:
            raise ValueError("Technical text mismatch")
        editions.add(v["url"])
        groups.add(v["group"])
        totals[k] += 1
        splits[v["split"]] += 1
    charts = {r["case"]: r for r in matrix("data-viz", ["external"])}
    count = 0
    for v in read(CHARTS):
        old = charts.pop(v["case"])
        if old["source"] != "vl.zip" or old["group"] != v["group"] or old["model"] != v["model"]:
            raise ValueError("Unmatched diagram")
        if not v["url"].startswith(source_url(info["vl.zip"], "")) or v["year"] >= 2022:
            raise ValueError("Unexpected chart")
        for side, x in zip(("human", "ai"), old["x"], strict=True):
            im = v["images"][side]
            path = ROOT / "charts" / f"{v['case']}-{side}.png"
            if im["file"] != path.relative_to(ROOT).as_posix() or sha256(path) != im["sha256"]:
                raise ValueError("Chart file mismatch")
            if pixels:
                from .pixels import features as raster

                if vector(schema("data-viz")["columns"], raster(path, "data-viz")) != x:
                    raise ValueError("Rendered chart disagreement")
        count += 1
    licenses = {n: sha256(notice_path(n)) for n, v in ARCHIVES.items() if v[2]}
    if not count or set(totals) != set(ARCHIVES) - {"vl.zip"}:
        raise ValueError("Empty collection")
    return dict(
        text_pairs=sum(totals.values()),
        sources=dict(totals),
        documents=len(editions),
        groups=len(groups),
        partitions=dict(splits),
        chart_pairs=count,
        notices=licenses,
        text=sha256(TECH),
        charts=sha256(CHARTS),
    )


def library():
    if sha256(TECH) != load_json(INFO)["text"]:
        raise ValueError("Changed technical examples")
    yield from read(TECH)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["export", "verify", "show"])
    p.add_argument("--index", type=int, default=1)
    p.add_argument("--split", default="test", choices=("train", "dev", "cal", "test"))
    p.add_argument("--domain", default="architecture", choices=TEXTS)
    p.add_argument("--pixels", action="store_true")
    a = p.parse_args()
    if a.stage == "export":
        notices()
        write(TECH, sorted(technical(), key=lambda v: v["case"]))
        write(CHARTS, sorted(chart_cases(), key=lambda v: v["case"]))
        result = audit(True)
        save_json(INFO, result)
        print(result)
    elif a.stage == "show":
        matches = [v for v in library() if v["domain"] == a.domain and v["split"] == a.split]
        if not 1 <= a.index <= len(matches):
            p.error(f"样本序号范围 1 到 {len(matches)}")
        print(json.dumps(matches[a.index - 1], ensure_ascii=False, indent=2))
    elif audit(a.pixels) != load_json(INFO):
        raise ValueError("Changed collection")
