"""Local-only offsets joining public case numbers to a separate, completed study workspace."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .catalog import DATA, DOMAINS, STUDIES, schema, sha256
from .common import RAW, ROOT, read

INDEX = Path("work/reader/offsets.sqlite3")
VERSION = 1
BY_DOMAIN = {d: study for study, domains in STUDIES.items() for d in domains}
SIDES = ("human", "ai")
SPLITS = ("test", "external", "cal", "dev", "train")


def workspace(path):
    root = path.resolve(strict=True)
    study_inside = ROOT.is_relative_to(root) and ROOT != root / "build"
    if root.is_relative_to(ROOT) or study_inside or not root.is_dir():
        raise ValueError("请选择工作区，不能位于公开仓库中")
    for p in ("work", "raw"):
        folder = (root / p).resolve(strict=True)
        if not folder.is_dir() or not folder.is_relative_to(root):
            raise ValueError("缺少工作区内的原件或处理目录")
    if not (root / INDEX).resolve().is_relative_to((root / "work").resolve()):
        raise ValueError("请检查本机索引目录")
    os.chdir(root)


def inside(root, path):
    base = root.resolve(strict=True)
    target = Path(path).resolve(strict=True)
    if not target.is_relative_to(base) or not target.is_file():
        raise ValueError("索引指向未登记的位置")
    return target


def source(d):
    return inside(Path("work"), Path("work") / (BY_DOMAIN[d] + ".jsonl.gz"))


def lines(path):
    offset = 0
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line), offset, hashlib.sha256(line).digest()
            offset += len(line)


def at(path, offset, digest):
    with gzip.open(path, "rb") as f:
        f.seek(offset)
        data = f.readline(8 * 1024 * 1024)
    if hashlib.sha256(data).digest() != digest:
        raise ValueError("样本和索引不匹配，请核对工作区")
    return json.loads(data)


def media_positions(study, wanted):
    """Read only row keys. Data bytes stay in the research archive."""
    import pyarrow.parquet as pq

    for file, needed in sorted(wanted.items()):
        path = inside(RAW, RAW / file)
        if path.suffix != ".parquet":
            raise ValueError("Unexpected media file")
        reader = pq.ParquetFile(path)
        if study == "speech":
            field = "audio_file_name" if "audio_file_name" in reader.schema_arrow.names else "path"
            columns = [field]
        elif study == "paired":
            columns = ["source_real_id", "generator", "label"]
        else:
            columns = ["label"]
        index = 0
        for group in range(reader.num_row_groups):
            data = reader.read_row_group(group, columns=columns).to_pylist()
            for j, r in enumerate(data):
                if study == "paired":
                    key = (str(r["source_real_id"]), r["generator"])
                elif study == "speech":
                    key = r[field] if field == "audio_file_name" else Path(r[field]).stem
                else:
                    key = index + j
                if key in needed:
                    case, side = needed.pop(key)
                    if study != "speech" and int(r["label"]) != (1 - side if study == "cifake" else side):
                        raise ValueError("Incorrect archive side")
                    yield case, side, group, j
            index += len(data)
        if needed:
            raise ValueError(f"{len(needed)} missing {study} samples")


def add_media(db, study, wanted):
    for c, side, group, in_group in media_positions(study, wanted):
        db.execute("INSERT INTO locations VALUES (?,?,?,?)", (c, side, group, in_group))


def resolve_indices(db, study, inputs):
    if study not in ("speech", "paired", "cifake"):
        return
    wanted = defaultdict(dict)
    n = 0
    if study == "speech":
        from .speech import choose

        rows = (r for r in choose() if r["case"] in inputs)
    else:
        rows = (r for r in read(source(STUDIES[study][0])) if r["case"] in inputs)
    for r in rows:
        c = r["case"]
        if study == "speech":
            if [r["source"], r["ai_source"]] != inputs[c]:
                raise ValueError("Speech file changed")
            keys = (r["human"], r["ai"])
        elif study == "paired":
            keys = ((r["locator"], "real"), (r["locator"], r["model"]))
        else:
            keys = tuple(int(v) for v in r["locator"].split("/"))
        for i, key in enumerate(keys):
            data = wanted[inputs[c][i]]
            if key in data:
                raise ValueError("Repeated source media")
            data[key] = c, i
            n += 1
    if n != 2 * len(inputs):
        raise ValueError("Incomplete binary input map")
    add_media(db, study, wanted)


def pair_study(db, study):
    entries = {}
    for r, pos, digest in lines(source(STUDIES[study][0])):
        c = r["case"]
        if c in entries or r["domain"] not in STUDIES[study]:
            raise ValueError("Duplicate or mislabeled case")
        s = r["source"]
        fields = [r[k] for k in ("split", "group", "year", "lang", "model")]
        entries[c] = (pos, digest, r["domain"], fields, [s, r.get("ai_source", s)])
    media = {}
    total = len(entries)
    for d in STUDIES[study]:
        public = DATA / (d + ".jsonl.gz")
        s = schema(d)
        if s["sha256"] != sha256(public):
            raise ValueError("Public data changed")
        counts = Counter()
        for r, offset, digest in lines(public):
            c = r["case"]
            pos, local_digest, domain, fields, files = entries.pop(c)
            if domain != d or fields != [r[k] for k in ("split", "group", "year", "lang", "model")]:
                raise ValueError("Pairing inconsistent")
            if study in ("speech", "paired", "cifake"):
                media[c] = files
            partition = r["split"]
            counts[partition] += 1
            db.execute(
                "INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?)",
                (d, c, partition, counts[partition], pos, local_digest, offset, digest),
            )
        if dict(counts) != {k: v for k, v in s["counts"].items() if v}:
            raise ValueError("Incorrect split sizes")
        db.execute("INSERT INTO versions VALUES (?,?)", (d, s["sha256"]))
    if entries:
        raise ValueError(f"Unlinked local cases in {study}")
    resolve_indices(db, study, media)
    print(study, total, "linked", flush=True)


def layout(db):
    db.executescript("""
        CREATE TABLE pairs(
          domain TEXT NOT NULL, id TEXT NOT NULL, split TEXT NOT NULL, ordinal INTEGER NOT NULL,
          private_pos INTEGER NOT NULL, private_hash BLOB NOT NULL,
          public_pos INTEGER NOT NULL, public_hash BLOB NOT NULL,
          PRIMARY KEY(domain,id), UNIQUE(domain,split,ordinal)
        ) WITHOUT ROWID;
        CREATE TABLE locations(
          id TEXT NOT NULL, side INTEGER NOT NULL CHECK(side IN (0,1)),
          row_group INTEGER NOT NULL, item INTEGER NOT NULL, PRIMARY KEY (id,side)
        ) WITHOUT ROWID;
        CREATE TABLE versions(domain TEXT PRIMARY KEY, digest TEXT NOT NULL) WITHOUT ROWID;
    """)
    db.execute(f"PRAGMA user_version={VERSION}")


def counts(db):
    if db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
        raise ValueError("索引版本不匹配")
    totals = {d: {} for d in DOMAINS}
    for d, key, n in db.execute("SELECT domain, split, count(*) FROM pairs GROUP BY domain, split"):
        totals[d][key] = n
    versions = dict(db.execute("SELECT domain,digest FROM versions"))
    for d in DOMAINS:
        s = schema(d)
        if versions.get(d) != s["sha256"] or totals[d] != {k: v for k, v in s["counts"].items() if v}:
            raise ValueError("本机样本库与公开版本不一致")
    expected = 2 * sum(sum(totals[d].values()) for d in ("photo", "photo-32", "speech"))
    if db.execute("SELECT count(*) FROM locations").fetchone()[0] != expected:
        raise ValueError("媒体位置缺失")
    return totals


def build():
    INDEX.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=INDEX.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            layout(db)
            for study in STUDIES:
                pair_study(db, study)
                db.commit()
            sizes = counts(db)
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
        tmp.replace(INDEX)
    finally:
        tmp.unlink(missing_ok=True)
    print(len(sizes), "domains", sum(sum(v.values()) for v in sizes.values()), "pairs", flush=True)


def connect():
    db = sqlite3.connect(inside(Path("work"), INDEX).as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def lookup(db, d, split="test", index=1, case=None):
    if d not in DOMAINS or split not in SPLITS or type(index) is not int or index <= 0:
        raise ValueError("未知领域、分区或序号")
    if case is not None:
        if not isinstance(case, str) or len(case) != 24 or any(c not in "0123456789abcdef" for c in case):
            raise ValueError("无效的样本编号")
        condition, values = "domain=? AND id=?", (d, case)
    else:
        condition, values = "domain=? AND split=? AND ordinal=?", (d, split, index)
    item = db.execute("SELECT * FROM pairs WHERE " + condition, values).fetchone()
    if not item:
        raise ValueError("没有找到这一份材料")
    _, c, split, index, local_pos, local_hash, pub_pos, pub_hash = item
    raw = at(source(d), local_pos, local_hash)
    public = at(DATA / (d + ".jsonl.gz"), pub_pos, pub_hash)
    if not (
        c == raw["case"] == public["case"] and split == raw["split"] == public["split"] and raw["domain"] == d
    ):
        raise ValueError("编号与文件不匹配")
    return index, public, raw
