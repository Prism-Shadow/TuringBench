"""Historical audit of the complete CIFAKE mirror via exact JPEG luma matching."""

from __future__ import annotations

from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from .catalog import RESULTS, load_json, save_json, sha256
from .common import RAW, RELEASE, read, write

OUTPUT = RELEASE / "sources/cifar-luma.jsonl.gz"
REPORT = RESULTS / "cifar-luma.json"


def plane(raw):
    from PIL import Image

    with Image.open(BytesIO(raw), formats=["JPEG"]) as im:
        if im.size != (32, 32) or im.mode != "RGB":
            raise ValueError("Expected a color JPEG at its native size")
        im.draft("L", im.size)
        if im.mode != "L" or im.size != (32, 32):
            raise ValueError("JPEG luma unavailable")
        return im.tobytes()


def audit():
    from .pictures import cifake_batches
    from .verify_tiny import originals

    db = defaultdict(list)
    for key, raw in originals():
        db[plane(raw)].append(key)
    n = sum(len(c) for c in db.values())
    if n != 60000:
        raise ValueError("Incomplete original archive")
    initial = {r["case"]: r["candidates"] for r in read(RELEASE / "sources/cifar-anchors.jsonl.gz")}
    other = {r["case"]: r["nearest"] for r in load_json(RESULTS / "cifar-unresolved.json")}
    wanted = {
        (Path(r["source"]).name.split("-")[0], int(r["locator"].split("/")[0])): r["case"]
        for r in read("work/cifake.jsonl.gz")
    }
    if set(wanted.values()) != set(initial) or len(wanted) != len(initial):
        raise ValueError("Inconsistent released case keys")
    used = Counter()
    stats = defaultdict(Counter)
    output = []
    for part in ("test", "train"):
        for batch in cifake_batches(RAW / "cifake" / (part + "-00000-of-00001.parquet"), part):
            for j, label, raw, _ in batch:
                keys = db.get(plane(raw), ())
                status = "missing" if not keys else "unique" if len(keys) == 1 else "ambiguous"
                match = len(keys) == 1 and (keys[0][0] == "test_batch.bin") == (part == "test")
                for group in ("all", part):
                    side = stats[group + ("_human" if label else "_model")]
                    side["n"] += 1
                    side[status] += 1
                    side["unique_same_partition"] += int(match)
                if not label:
                    continue
                if len(keys) == 1:
                    used[keys[0]] += 1
                case = wanted.pop((part, j), None)
                if not case:
                    continue
                expected = [tuple(k[:3]) for k in initial[case]]
                if not expected:
                    expected.append(tuple(other[case]))
                same = len(keys) == 1 and keys[0] in expected
                for section in ("released", "inside_rgb" if initial[case] else "outside_rgb"):
                    a = stats[section]
                    a["n"] += 1
                    a[status] += 1
                    a["unique_same_partition"] += int(match)
                    a["same_as_prior_location"] += int(same)
                output.append(dict(case=case, partition=part, anchors=list(keys)))
    if wanted or any(stats["all_" + k]["n"] != 60000 for k in ("human", "model")):
        raise ValueError("Incomplete mirror")
    write(OUTPUT, sorted(output, key=lambda r: r["case"]))
    report = dict(
        archive=n,
        distinct_luma=len(db),
        matched_once=sum(c == 1 for c in used.values()),
        matched_repeatedly=sum(c > 1 for c in used.values()),
        matches=dict(stats),
        mapping_sha256=sha256(OUTPUT),
    )
    save_json(REPORT, report)
    print(report)


if __name__ == "__main__":
    audit()
