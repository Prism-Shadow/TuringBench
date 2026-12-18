"""Freeze only the public archives, selected bibliographic fields and checkpoints used in the study."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from .catalog import save_json, sha256
from .common import RAW, RELEASE, write
from .conference import SERIES

INDEX = RELEASE / "sources"
COLLECTIONS = {
    "navigation": "wiki.tgz",
    "games": "grid.csv grid_bmt.csv grid_gp.csv grid_surface1.json grid_surface2.json coop.pkl cook_hh.csv",
    "workflows": "keys.zip apps.zip",
    "save": "events.zip",
    "review": "review/ wp.tar.gz",
    "dialog": "dialog/",
    "fed": "fed/",
    "boundary": "roft/",
    "indirect": "circa/",
    "support": "support/",
    "genres": "genres/",
    "movie-opinions": "cine-review/",
    "webpage-gaze": "webpage_dataset.zip",
    "choices": "choices/",
    "referents": "coref/",
    "twins": "twins/",
    "arithmetic": "arithmetic/",
    "verse": "verse/",
    "meetings": "ami/",
    "earlier-layouts": "earlier-acl/",
    "chorale": "sapp-2021.zip js-fakes-2021.zip js-fakes-2024.zip coco/",
    "poster-votes": "layout2014/",
    "news-translation": "wmt21/",
    "coauthor": "coauthor/",
    "tti": "tti/",
    "grounded": "grounded/",
    "audit-text": "audit-text/",
    "news": "thuc/ cred/",
    "leads": "xsum/",
    "book-snapshots": "book-check/",
    "qa-history": "older-qa/",
    "period": "period/",
    "page-history": "page-anchors/",
    "early-links": "tech-pages/",
    "writers": "writer-cc/ writer-ia/",
    "teams": "teams/",
    "chart-readers": "chart-history/",
    "learner": "pelic/",
    "cinema": "cinema/",
    "puns": "puns/MTurk_aggregate_results/ puns/data/semeval/hetero/ puns/scripts/compose_HIT.py",
    "edits": "opai/",
    "revisions": "revisions/",
    "conference": "acl-pdf/ " + " ".join("acl-review/" + s + ".xml" for s in SERIES),
    "older-images": "older-images/",
    "lens": "lens/",
    "code-plus": "plus/",
    "synthbuster": "synthbuster.zip",
    "voice-matched": "lsv/ libritts/train-clean-100.tar.gz",
    "zh-history": "ad-phvm.zip lccc-base.zip",
    "turntaking": "irc.zip",
    "text": "go.zip rustblog.zip weekly.zip rfc.zip peps.zip swift.zip blogs.zip meld.csv mustard.json kdconv.zip ed.tgz daily.zip ad.json wmt18.tgz wmt19.tgz wmt20.tgz pg19.parquet pg19test.parquet pg/",
    "zh": "essay/ fiction/ meituan/ oi.zip",
    "social": "lccc0.parquet lccc1.parquet",
    "qa": "eli5/ hc3-en.jsonl hc3-open.jsonl",
    "abstracts": "arxiv/ raid.csv raidplus.parquet bias.json",
    "ui": "web.zip",
    "chart": "vis/ vl.zip vldata.zip",
    "editing": "boards/ films/ prelinger/ travel/ ducks.zip",
    "design": "slides.zip slide-pbi.zip crello-v1.zip " + " ".join(f"crello{i}.parquet" for i in range(38)),
    "paired": "paired/ train2017.zip",
    "cifake": "cifake/ cifar10.tar.gz",
    "speech": "la/ voice/ la.central ASVspoof2019.LA.cm.dev.trl.txt.deflate ASVspoof2019.LA.cm.eval.trl.txt.deflate ASVspoof2019.LA.cm.train.trn.txt.deflate",
    "code": "mbpp.jsonl he.jsonl.gz wasi.zip",
}
MODEL_NAMES = {
    "q4": "Qwen/Qwen3-4B-Instruct-2507",
    "q25": "Qwen/Qwen2.5-1.5B-Instruct",
    "phi": "microsoft/Phi-4-mini-instruct",
    "student": "Qwen/Qwen3-0.6B",
    "labse": "sentence-transformers/LaBSE",
    "ministral": "mistralai/Ministral-3-3B-Instruct-2512",
    "qvl": "Qwen/Qwen3-VL-4B-Instruct",
    "clip": "openai/clip-vit-large-patch14",
    "dino": "facebook/dinov2-small",
}
ATTRIBUTES = (
    "name",
    "url",
    "sha256",
    "size",
    "retrieved",
    "asof",
    "collection",
    "revision",
    "byte_start",
    "byte_end",
    "author_hash",
    "mtime",
    "wire_bytes",
    "created",
    "license",
    "project",
)


def freeze_books():
    import pyarrow.parquet as pq

    ids = {p.stem for p in (RAW / "pg").glob("*.txt")}
    for name in ("pg19.parquet", "pg19test.parquet"):
        for url in pq.ParquetFile(RAW / name).read(columns=["url"])["url"].to_pylist():
            ids.add(url.rstrip("/").split("/")[-1])
    with gzip.open(RAW / "pg.csv.gz", "rt", encoding="utf-8-sig") as f:
        books = [
            {
                "Text#": r["Text#"],
                "Issued": r["Issued"],
                "Language": r["Language"],
                "Authors": r["Authors"].split(";")[0],
                "Subjects": "fiction" if "fiction" in r["Subjects"].lower() else "",
            }
            for r in csv.DictReader(f)
            if r["Text#"] in ids and r["Issued"] < "2022"
        ]
    path = INDEX / "books.jsonl.gz"
    write(path, books)
    catalog = json.loads(Path("origin/pg.csv.gz.json").read_text(encoding="utf-8"))
    save_json(INDEX / "book-catalog.json", dict(archive=catalog, selected=len(books), sha256=sha256(path)))


def model_index():
    models = {}
    for alias, name in MODEL_NAMES.items():
        folder = Path("models") / name.split("/")[-1]
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["id"] != name or not re.fullmatch("[a-f0-9]{40}", meta["sha"]):
            raise ValueError("Unexpected checkpoint")
        files = []
        for path in sorted(folder.rglob("*")):
            if (
                not path.is_file()
                or path.name in {"meta.json", "README.md"}
                or path.suffix in {".part", ".from"}
            ):
                continue
            key = path.relative_to(folder).as_posix()
            remote = next(e for e in meta["siblings"] if e["rfilename"] == key)
            h = sha256(path)
            if remote.get("lfs", {}).get("sha256", h) != h or path.stat().st_size != remote["size"]:
                raise ValueError(f"Checkpoint mismatch {key}")
            files.append(dict(name=key, sha256=h, size=path.stat().st_size))
        if not any(f["name"].endswith("safetensors") for f in files):
            raise ValueError("Missing weights")
        models[alias] = dict(id=name, sha=meta["sha"], files=files)
        print(alias, len(files), flush=True)
    save_json(INDEX / "models.json", models)


def archives():
    rows = []
    for study, keys in COLLECTIONS.items():
        size = 0
        for key in keys.split():
            files = (
                sorted(Path("origin", key).rglob("*.json"))
                if key.endswith("/")
                else [Path("origin", key + ".json")]
            )
            if not files:
                raise ValueError(f"Missing files for {key}")
            for file in files:
                item = json.loads(file.read_text(encoding="utf-8"))
                path = RAW / item["name"]
                if study == "poster-votes" and item["name"].startswith("layout2014/images/"):
                    from .poster_archive import image_urls

                    url = image_urls()[item["name"]]
                    if "url" in item:
                        raise ValueError("Do not publish per-worker URLs")
                else:
                    url = item["url"]
                if path.stat().st_size != item["size"] or urlparse(url).scheme != "https":
                    raise ValueError(file)
                info = {k: item[k] for k in ATTRIBUTES if k in item}
                if item["name"].startswith("vis/"):
                    info.pop("url")
                    if int(path.stem) != info["project"]:
                        raise ValueError("Wrong repository number")
                rows.append(dict(study=study, **info))
                size += item["size"]
        print(study, size, flush=True)
    if len(rows) != len({r["name"] for r in rows}):
        raise ValueError("Duplicate source")
    write(INDEX / "files.jsonl.gz", sorted(rows, key=lambda r: r["name"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["books", "models", "files"])
    stage = parser.parse_args().step
    {"books": freeze_books, "models": model_index, "files": archives}[stage]()
