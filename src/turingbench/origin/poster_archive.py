"""Read dated public graphic design studies. No participant names or per-worker URLs in public records."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .catalog import save_json, sha256
from .common import RAW

BASE = "https://www.dgp.toronto.edu/~donovan/layout/"
ARCHIVE = RAW / "layout2014"
SOURCE = {
    "designLayout.pdf": "3f69405bbf847c94890ae679bea83ea921237cd985e31d8509537e57ca21f474",
    "appendix.pdf": "9bf65e6c97853fcf4c6bc8f85aa070b9f6dc7f900392f20f9ff065b00c8b6704",
    "bibtex.txt": "1653f12f2a013d9e03a58eb6ac18f46bf54b41bf1c0120c208a3a167b4ef7b2e",
    "index.html": "c2d15820418e68713935068c40c474aa38ad3ed819262d35967c4a0e658c38af",
    "retargetDesignerResults.html": "2aebf13a722997db69e9dc6ee6352413516f592d2cc4392332a25421052cc07d",
    "retargetResults.html": "f1ea075ea5fdb3288ebb3018438e9e52fc6b80acf5c90be99f18ef3276329fd2",
    "retargetTrainingData.html": "0c5693f384b8391cff2aaeaaf4a403d739e4455607faed0e821e0c5f7025cfd5",
    "improvementTrainingData.html": "6af053faba0b7a41d1cf8e9d77fddb5aa1602dc8a38d389d9d029483b7d1339e",
    "improvementResultsAll.html": "ea55aad68e8f75b10bbb24dc1b6d77b2b956ecadf6b5726f791a50fbdaac7bb9",
    "improvementResultsBest.html": "16dbe2ba8e0d7c57b1a92d5f27ae8577dc82482434adda6b42e2ab5335279723",
    "improvementResultsWorst.html": "e79380ab56651e5e8a63b057b45ea91082119ef0fa9ba40021bb2dfc4ba81d59",
}
PAGES = {
    "designer": "retargetDesignerResults",
    "random": "improvementResultsAll",
    "best": "improvementResultsBest",
    "worst": "improvementResultsWorst",
}
LOCAL = threading.local()


def fetch(remote, path, digest=None):
    from io import BytesIO

    import requests
    from PIL import Image

    def check(data):
        if digest:
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Different archive")
        else:
            if not data.startswith(b"\xff\xd8") or len(data) > 4_000_000:
                raise ValueError("Unexpected poster")
            with Image.open(BytesIO(data)) as im:
                if im.format != "JPEG" or max(im.size) > 4096:
                    raise ValueError("Unexpected design format")
                im.load()

    if path.is_file():
        check(path.read_bytes())
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(4):
        try:
            doc = LOCAL.session.get(BASE + remote, timeout=(8, 50))
            doc.raise_for_status()
            check(doc.content)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(doc.content)
            part.replace(path)
            return
        except (OSError, ValueError, requests.RequestException) as e:
            if attempt == 3 or getattr(getattr(e, "response", None), "status_code", None) in (403, 404):
                raise RuntimeError(f"Unavailable design file {path.name}") from None
            time.sleep(2**attempt)


def index():
    for filename, expected in SOURCE.items():
        dest = ARCHIVE / filename
        if sha256(dest) != expected:
            raise ValueError("Unexpected graphic design archive")
    return {
        Path(name).stem: (ARCHIVE / name).read_text("latin-1") for name in SOURCE if name.endswith(".html")
    }


def parse(page, html):
    professional = page == "designer"
    if professional:
        # Original composition, automatic retarget, professional retarget.
        chunks = html.split("<hr>Test ")[1:]
        pattern = r"(\d+)<br>Design (\w+)<br>.*?Automatic Votes: (\d+).*?Designer Votes: (\d+)"
    else:
        chunks = html.split("<tr><td>Row ")[1:]
        pattern = r"(\d+)<br>Design (\w+)<br>.*?Original Design Votes: (\d+).*?Improved Design Votes: (\d+)"
    if len(chunks) != (90 if professional else 196):
        raise ValueError(f"Incomplete result page for {page} ({len(chunks)})")
    sources = Counter()
    for i, text in enumerate(chunks, 1):
        fields = re.match(pattern, text, re.S)
        links = re.findall(r'<img src="(\./[\w]+/[-\w.]+\.jpg)"', text)
        if not fields or int(fields[1]) != i or len(links) != (3 if professional else 2):
            raise ValueError(f"Malformed comparison {page} {i}")
        name = fields[2]
        v1, v2 = int(fields[3]), int(fields[4])
        if professional:
            family, key = name.rsplit("_", 1)
            if not links[0].endswith("/" + name + "_orig.jpg") or not all(
                "/" + name + "_" in l for l in links
            ):
                raise ValueError("Design id mismatch")
            human, automatic = v2, v1
            links = [links[2], links[1], links[0]]
        else:
            parts = [re.search(r"/p-(\w+?)_(\d+)_", l) for l in links]
            if any(not p or p[1] != name for p in parts) or parts[0][2] != parts[1][2]:
                raise ValueError("Design changed between versions")
            family, key = name, parts[0][2]
            human, automatic = v1, v2
        if not key.isdigit() or not re.fullmatch("[a-z0-9]+", family) or human + automatic <= 0:
            raise ValueError("Unexpected record")
        topic = f"{family}_{key}"
        sources[topic] += 1
        entry = dict(
            case=f"{page}-{i:03d}", panel=page, family=family, topic=topic, human=human, automatic=automatic
        )
        yield entry, [PAGES[page] + "/" + f[2:] for f in links]
    if len(sources) != (90 if professional else 98) or set(sources.values()) != {1 if professional else 2}:
        raise ValueError("Repeated source designs")


def rows():
    tables = index()
    training = {}
    for tag in ("retarget", "improvement"):
        training[tag] = set(re.findall(r"src=(\w+?_\d+)_[01]\.png", tables[tag + "TrainingData"]))
        if len(training[tag]) != 12:
            raise ValueError("Incomplete training file list")
    for panel, folder in PAGES.items():
        for r, urls in parse(panel, tables[folder]):
            r["training_names"] = [t for t, v in training.items() if r["topic"] in v]
            files = [ARCHIVE / "images" / f"{r['case']}-{i}.jpg" for i in range(len(urls))]
            yield r, files, urls


@lru_cache(maxsize=1)
def image_urls():
    return {
        p.relative_to(RAW).as_posix(): BASE + u
        for _, paths, urls in rows()
        for p, u in zip(paths, urls, strict=True)
    }


def record(paths):
    for f, url in paths.items():
        name = f.relative_to(RAW).as_posix()
        target = Path("origin") / (name + ".json")
        if target.exists():
            continue
        info = dict(
            name=name,
            size=f.stat().st_size,
            sha256=sha256(f),
            asof="2014",
            collection="Learning Layouts for Single-Page Graphic Designs",
            retrieved=datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
        )
        if "/images/" not in name:
            info["url"] = url
        save_json(target, info)


def collect(workers=3):
    named = {}
    for name, digest in SOURCE.items():
        remote = Path(name).stem + "/index.html" if name.endswith(".html") and name != "index.html" else name
        fetch(remote, ARCHIVE / name, digest)
        named[ARCHIVE / name] = BASE + remote
    jobs = [(url, f) for _, files, urls in rows() for f, url in zip(files, urls, strict=True)]
    if len(jobs) != 1446:
        raise ValueError("Incomplete poster requests")

    def one(job):
        try:
            fetch(*job)
        except RuntimeError as e:
            return str(e)
        return None

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(one, jobs), 1):
            if result:
                errors.append(result)
            if i % 100 == 0 or i == len(jobs):
                print(i, len(jobs), "missing", len(errors), errors[:3], flush=True)
            if len(errors) >= 30:
                raise RuntimeError("Multiple unavailable images")
    if errors:
        raise RuntimeError(str(errors[:10]))
    record({**named, **{f: BASE + u for u, f in jobs}})


if __name__ == "__main__":
    collect()
