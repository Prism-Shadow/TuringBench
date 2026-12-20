"""Cross-check the Chinese dialogue mirror and clothing briefs against the authors' earlier archives."""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from zipfile import ZipFile

from .catalog import DATA, RESULTS, save_json, schema, sha256, vector
from .common import RAW, read, uid, write
from .samples_text import clean, eligible
from .social_zh import tidy

AD = RAW / "ad-phvm.zip"
SOCIAL = RAW / "lccc-base.zip"
ORIGINAL = "data/data.jsonl"
ASSIGNED = "data/processed/attribute_assigned_data.jsonl"
TRAINING = "data/processed/train.jsonl"
CONVERSATIONS = "LCCC-base_train.json"
VARIANTS = ("study", "assigned", "original")
TEXTS = Path("work/phvm.jsonl.gz")
ADS = DATA / "copy-history.jsonl.gz"


def batches(f):
    """Read one JSON array of dialogue arrays in bounded batches without logging any message."""
    start = f.readline().strip()
    if start != b"[":
        raise ValueError("Unexpected LCCC container")
    remainder = b""
    while block := f.read(1 << 20):
        buffer = remainder + block
        part, middle, tail = buffer.rpartition(b"\n],\n")
        if not middle:
            raise ValueError("Unexpected LCCC formatting")
        yield from json.loads(b"[" + part + b"\n]]")
        remainder = tail
    yield from json.loads(b"[" + remainder)


def dialogues():
    import pyarrow.parquet as pq

    selected = {r["locator"]: r for r in read("work/text.jsonl.gz") if r["source"].startswith("lccc")}

    def pq_rows():
        for name in ("lccc0.parquet", "lccc1.parquet"):
            offset = 0
            for batch in pq.ParquetFile(RAW / name).iter_batches(batch_size=8192, columns=["dialog"]):
                for item in batch.column(0).to_pylist():
                    yield name, offset, item
                    offset += 1

    seen = Counter()
    total = different = 0
    with ZipFile(SOCIAL) as z, z.open(CONVERSATIONS) as f:
        y, m, d = z.getinfo(CONVERSATIONS).date_time[:3]
        for reference, (source, ix, mirror) in zip(batches(f), pq_rows(), strict=True):
            total += 1
            different += reference != mirror
            key = uid("lccc-row", source, ix)
            if key in selected:
                r = selected.pop(key)
                context = "\n".join("AB"[j % 2] + ": " + tidy(s) for j, s in enumerate(reference[-5:-1]))
                if context != r["context"] or tidy(reference[-1]) != r["human"]:
                    raise ValueError("Unexpected change in a selected dialogue")
                seen[r["domain"]] += 1
            if total % 1000000 == 0:
                print("compared", total, "different", different, flush=True)
    if selected or y >= 2022 or not seen:
        raise ValueError("Unresolved dialogue")
    save_json(
        RESULTS / "lccc-history.json",
        dict(
            compared=total,
            equal=total - different,
            selected=seen,
            date=[y, m, d],
            member=CONVERSATIONS,
            archive=sha256(SOCIAL),
            shards=[sha256(RAW / n) for n in ("lccc0.parquet", "lccc1.parquet")],
        ),
    )
    print("dialogues", total, "different", different, seen, flush=True)


def joined(s):
    return re.sub(r"\s+", "", clean(s))


def attr(v):
    return tuple(sorted(joined("#".join(pair)) for pair in v["feature"]))


def identifier(v):
    return v.get("file") or v["image_url"]


def compatible(text, other):
    """All literal pieces must agree, in order, with nonempty gaps only at controls."""
    parts = re.split("<UNK>|BRAND", text)
    # Linear scan avoids backtracking over several adjacent masks.
    if len(parts) == 1:
        return text == other
    if not other.startswith(parts[0]) or not other.endswith(parts[-1]):
        return False
    cursor = len(parts[0])
    for part in parts[1:-1]:
        start = other.find(part, cursor + 1)
        if start < 0:
            return False
        cursor = start + len(part)
    return cursor + 1 + len(parts[-1]) <= len(other)


def trace():
    """Three versions, including the genuine text before vocabulary and brand substitution."""
    rows = {int(r["locator"]): r for r in read("work/text.jsonl.gz") if r["domain"] == "copywriting"}
    selected = {}
    with ZipFile(AD) as z:
        if max(z.getinfo(member).date_time[0] for member in (TRAINING, ASSIGNED, ORIGINAL)) != 2019:
            raise ValueError("Unexpected PHVM edition")
        with z.open(TRAINING) as f:
            for i, line in enumerate(f):
                if i not in rows:
                    continue
                v = json.loads(line)
                r = rows.pop(i)
                attrs = tuple(sorted(joined(r["context"]).split("*")))
                human = joined(r["human"])
                candidate = joined(v["desc"])
                same = human == candidate
                # One text has multiple entity-encoding layers in the authors' tokenized file.
                for _ in range(3):
                    if human == candidate:
                        break
                    candidate = html.unescape(candidate)
                if attrs != attr(v) or human != candidate:
                    raise ValueError("Example does not correspond to the original training file")
                k = identifier(v)
                if k in selected:
                    raise ValueError("Duplicate product")
                selected[k] = (r, attrs, human, same)
        if rows:
            raise ValueError("Unmatched training position")
        raw = defaultdict(list)
        intermediate = defaultdict(list)
        for member, lookup in ((ORIGINAL, raw), (ASSIGNED, intermediate)):
            with z.open(member) as f:
                for i, line in enumerate(f):
                    v = json.loads(line)
                    k = identifier(v)
                    if k in selected:
                        lookup[k].append(v)

    for k, (r, attributes, text, same) in selected.items():
        choices = [v for v in intermediate[k] if compatible(text, joined(v["desc"]))]
        if len(choices) != 1 or not set(attributes) <= set(attr(choices[0])):
            raise ValueError("Unresolved attribute version")
        stage = joined(choices[0]["desc"])
        candidates = [
            clean(v["desc"].removeprefix("设计亮点")) for v in raw[k] if v["desc"].startswith("设计亮点")
        ]
        if len(candidates) != len(raw[k]) or not candidates:
            raise ValueError("Missing original")
        ranked = sorted(
            ((SequenceMatcher(None, joined(v), stage, autojunk=False).ratio(), v) for v in candidates),
            reverse=True,
        )
        similarity, value = ranked[0]
        # Two products have multiple records in the original export. Require a clear text match.
        if len(ranked) > 1 and (similarity < 0.9 or ranked[1][0] >= 0.5):
            raise ValueError("Ambiguous product ID")
        if not eligible(value, stage) or any(t in value for t in ("<UNK>", "BRAND")):
            raise ValueError("Unsafe original or retained control")
        yield dict(
            case=r["case"],
            split=r["split"],
            group=r["group"],
            context=r["context"],
            study=r["human"],
            assigned=stage,
            original=value,
            flags=dict(
                unknown=text.count("<UNK>"),
                brand=text.count("BRAND"),
                assigned_brand=stage.count("BRAND"),
                single_clean=same,
                attributes_same=attr(choices[0]) == attributes,
                candidate_count=len(candidates),
                similarity=round(similarity, 7),
            ),
        )


def ads():
    from .quality import text_checks
    from .writing import features

    items = sorted(trace(), key=lambda v: v["case"])
    write(TEXTS, items)
    names = schema("copywriting")["columns"]

    def expose():
        for r in items:
            choice = {key: vector(names, features(r[key])) for key in VARIANTS}
            outcomes = {}
            if r["split"] == "test":
                for key in VARIANTS:
                    vals = text_checks({**r, "domain": "copywriting", "lang": "zh"}, r[key], 0, {})
                    outcomes[key] = {
                        t: round(float(vals[t]), 7)
                        for t in ("coverage", "fabric_missing", "unstated_fabric")
                        if vals.get(t) is not None
                    }
            yield dict(case=r["case"], flags=r["flags"], x=choice, checks=outcomes)

    write(ADS, expose())
    print("originals", len(items), sha256(ADS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("ads", "dialogues"))
    {"ads": ads, "dialogues": dialogues}[p.parse_args().step]()
