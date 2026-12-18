"""Verify that the held-out design templates existed in the 2021 release of Crello."""

from __future__ import annotations

import argparse
import base64
import hashlib
import struct
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np

from .catalog import DATA, RESULTS, load_json, matrix, save_json, sha256
from .common import RAW, read, write

ARCHIVE = RAW / "crello-v1.zip"
MD5 = "jvDT0KR4ASQ0uyJeaKsJZA=="
MATCHES = DATA / "template-history.jsonl.gz"
INFO = RESULTS / "template-archive.json"
REPORT = RESULTS / "template-history.json"
FIELDS = ("left", "top", "width", "height")
DESIGNS = ("poster", "slide-aesthetics")


def parser():
    """Minimal reader for the SequenceExample protobuf, with no TensorFlow runtime."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    f = descriptor_pb2.FileDescriptorProto(name="layer_geometry.proto", syntax="proto3")

    def message(name, fields):
        m = f.message_type.add(name=name)
        for k, (col, many, kind) in enumerate(fields, 1):
            v = m.field.add(name=col, number=k, label=3 if many else 1)
            if isinstance(kind, str):
                v.type = 11
                v.type_name = "." + kind
            else:
                v.type = kind

    # Parse the repeated map entries explicitly to reject duplicate keys.
    for name, t in [("Bytes", 12), ("Float", 2), ("Int", 3)]:
        message(name + "List", [("value", True, t)])
    message("Feature", [("b", False, "BytesList"), ("f", False, "FloatList"), ("i", False, "IntList")])
    message("Pair", [("key", False, 9), ("value", False, "Feature")])
    message("Context", [("pairs", True, "Pair")])
    message("Repeated", [("values", True, "Feature")])
    message("Layer", [("key", False, 9), ("value", False, "Repeated")])
    message("Layers", [("pairs", True, "Layer")])
    message("Record", [("context", False, "Context"), ("layers", False, "Layers")])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Record")).FromString


def record_bytes(stream):
    """Read bounded TFRecords from a checksummed outer ZIP member."""
    while h := stream.read(12):
        if len(h) != 12:
            raise ValueError("Incomplete TFRecord prefix")
        size = struct.unpack("<Q", h[:8])[0]
        if not 0 < size < 100_000_000:
            raise ValueError("Invalid design record size")
        body = stream.read(size)
        if len(body) != size or len(stream.read(4)) != 4:
            raise ValueError("Truncated TFRecord")
        yield body


def geometry(record):
    attrs = {item.key: item.value for item in record.context.pairs}
    fields = {item.key: item.value.values for item in record.layers.pairs}
    if len(attrs) != len(record.context.pairs) or len(fields) != len(record.layers.pairs):
        raise ValueError("Duplicated template fields")
    name = attrs["id"].b.value[0].decode()
    shape = tuple(attrs["canvas_" + k].i.value[0] for k in ("width", "height"))
    kinds = [v.b.value[0].decode() for v in fields["type"]]
    boxes = [[v.f.value[0] for v in fields[k]] for k in FIELDS]
    for seq in boxes:
        if len(seq) != len(kinds):
            raise ValueError("Incomplete template")
    return name, shape, kinds, np.array(boxes).T


def match(a, b):
    from scipy.optimize import linear_sum_assignment

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not len(b) or a.ndim != 2 or a.shape[1] != 4:
        raise ValueError("Mismatched geometry")
    costs = np.abs(a[:, None] - b[None, :]).max(axis=-1)
    rows, cols = linear_sum_assignment(costs)
    gaps = costs[rows, cols]
    return dict(worst=float(gaps.max()), mean=float(gaps.mean()))


def targets():
    import pyarrow.parquet as pq

    sources = defaultdict(list)
    for r in read("work/design.jsonl.gz"):
        sources[r["source"]].append(r)
    out = {}
    for source, records in sorted(sources.items()):
        names = ["id", "canvas_width", "canvas_height", "type", *FIELDS]
        raw = pq.ParquetFile(RAW / source).read(columns=names).to_pylist()
        for r in records:
            item = raw[int(r["locator"])]
            k = item["id"]
            if k != r["source_id"] or k in out:
                raise ValueError("Unmatched template locator")
            w, h = item["canvas_width"], item["canvas_height"]
            coords = np.asarray([item[q] for q in FIELDS], float).T / np.array([w, h, w, h])
            text = coords[np.asarray(item["type"]) == 1]
            if len(text) != r["n_text"]:
                raise ValueError("Text layers changed")
            out[k] = dict(domain=r["domain"], case=r["case"], shape=(w, h), new_count=len(text), boxes=text)
    return out


def align(t, shape, original):
    out = {k: t[k] for k in ("domain", "case", "new_count")}
    if shape is None:
        return dict(**out, status="missing_id")
    if shape != t["shape"]:
        return dict(**out, status="different_canvas")
    if len(original) != t["new_count"]:
        return dict(**out, status="different_count", old_count=len(original))
    return dict(**out, status="compared", **match(original, t["boxes"]))


def collect():
    with ARCHIVE.open("rb") as f:
        if base64.b64encode(hashlib.file_digest(f, "md5").digest()).decode() != MD5:
            raise ValueError("Unexpected historical Crello release")
    active = targets()
    matches = {}
    parse = parser()
    n = 0
    with ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".tfrecord"):
                continue
            with z.open(name) as stream:
                for body in record_bytes(stream):
                    n += 1
                    r = parse(body)
                    slug = next(
                        item.value.b.value[0].decode() for item in r.context.pairs if item.key == "id"
                    )
                    if slug not in active:
                        continue
                    if slug in matches:
                        raise ValueError("Duplicate archived template")
                    _, shape, kinds, boxes = geometry(r)
                    boxes = boxes[np.array(kinds) == "textElement"]
                    matches[slug] = align(active[slug], shape, boxes)
            print(n, len(matches), flush=True)
    records = [matches[k] if k in matches else align(t, None, None) for k, t in sorted(active.items())]
    write(MATCHES, records)
    meta = dict(
        year=2021,
        records=n,
        ids=len(matches),
        selected=len(active),
        status=Counter(k["status"] for k in records),
        sha256=sha256(MATCHES),
        archive=sha256(ARCHIVE),
    )
    save_json(INFO, meta)
    print(meta, flush=True)


def subset(d, ids):
    from . import review_metrics
    from .classify import artifacts
    from .common import uid
    from .decision import decide, sample_flags
    from .evidence import VERSION, calibrated, score
    from .metrics import paired
    from .predictions import replay

    held = [v for v in matrix(d, ["test"]) if v["case"] in ids]
    if not held:
        return None
    groups = [r["group"] for r in held]
    quality = {}
    for k in ("weak_ink", "overprint"):
        h, a = zip(*(r["checks"][k] for r in held), strict=True)
        quality[k] = paired(groups, h, a, uid("retrospective", d), 1000, False)
    s, ref, settings, _ = artifacts(d)
    cache = replay(d)
    detectors = {}
    for engine in ("reference", "lora"):
        cal = settings[engine]
        probs = []
        decisions = []
        for r in held:
            for x in r["x"]:
                z = score(ref, x) if engine == "reference" else cache[uid(VERSION, d, x)]["margin"]
                p = calibrated(z, cal)
                probs.append(p)
                decisions.append(decide(cal, p, p, sample_flags(x, s, ref))[0])
        result, _ = review_metrics.assess(
            [0, 1] * len(held), probs, [g for g in groups for _ in range(2)], cal["high"], decisions
        )
        detectors[engine] = result
    return dict(pairs=len(held), groups=len(set(groups)), quality=quality, detectors=detectors)


def summary():
    meta = load_json(INFO)
    if sha256(MATCHES) != meta["sha256"]:
        raise ValueError("Changed historical template matches")
    full = list(read(MATCHES))
    if len(full) != meta["selected"]:
        raise ValueError("Missing historical checks")
    out = {}
    for d in DESIGNS:
        cases = [r for r in full if r["domain"] == d]
        pairs = matrix(d)
        ids = {v["case"] for v in cases}
        if len(cases) != len(ids) or ids != {r["case"] for r in pairs}:
            raise ValueError("Design sample changed")
        linked = {v["case"] for v in cases if v.get("worst", 1) <= 0.01}
        values = [v["worst"] for v in cases if v["status"] == "compared"]
        out[d] = dict(
            pairs=len(cases),
            status=Counter(r["status"] for r in cases),
            at_001=sum(x <= 0.001 for x in values),
            at_01=len(linked),
            median_max=float(np.median(values)) if values else None,
            splits=Counter(r["split"] for r in pairs if r["case"] in linked),
            restricted=subset(d, linked),
        )
        print(d, len(cases), len(linked))
    save_json(REPORT, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "summary"))
    a = p.parse_args()
    if a.stage == "collect":
        collect()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
