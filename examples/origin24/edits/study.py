"""Rebuild the sample, score all variants offline, and show transitions without selecting winners."""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "research/origin24/data/readable"
ENGINES = ("review", "reference")
STATES = ("model", "uncertain", "human")


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select():
    lanes = defaultdict(list)
    for fn in ("fiction", "technical"):
        for row in read(DATA / (fn + ".jsonl.gz")):
            if row["split"] == "test" and not row["clipped"]:
                lanes[row.get("domain", "fiction"), row["lang"]].append(row)
    for (domain, lang), rows in sorted(lanes.items()):
        groups = set()
        for row in sorted(rows, key=lambda r: digest("edit-study-v1/" + r["case"])):
            # Only one source group is available for Chinese fiction in this split.
            group = row["case"] if lang == "zh" else row["group"]
            if group in groups:
                continue
            groups.add(group)
            for side in ("human", "ai"):
                identifier = digest("blind-v1/" + row["case"] + side)[:10]
                editor = "AB"[(len(groups) + int(side == "ai")) % 2]
                yield (
                    identifier,
                    dict(
                        domain=domain,
                        side=side,
                        editor=editor,
                        case=row["case"],
                        group=row["group"],
                        lang=lang,
                        original=row[side],
                    ),
                )
            if len(groups) == 4:
                break


def samples():
    selected = dict(select())
    edits = list(read(HERE / "edits.jsonl"))
    if len(edits) != 32 or len(selected) != 32 or {e["id"] for e in edits} != selected.keys():
        raise ValueError("Incomplete sample")
    for row in edits:
        raw = selected[row["id"]]
        if any(raw[k] != row[k] for k in ("case", "editor", "side")) or ("feedback" in row) != (
            raw["side"] == "ai"
        ):
            raise ValueError(row["id"])
        for version in ("blind", "feedback"):
            if version in row:
                if (
                    row[version] == raw["original"]
                    or not 0.75 <= len(row[version]) / len(raw["original"]) <= 1.25
                ):
                    raise ValueError(f"Unchanged or outside length bounds: {row['id']}")
                raw[version] = row[version]
    return dict(sorted(selected.items()))


def query(item):
    return dict(
        score=round(item["probability"], 5),
        decision=item["decision"],
        fragments=[
            dict(excerpt=e["excerpt"], score_if_removed=round(e["without"], 5))
            for e in item["evidence"]["for_model"][:2]
        ],
    )


def score_all(items, out, device):
    if out.exists():
        raise ValueError("Use a new file")
    os.environ["TB_ROOT"] = str(ROOT)
    os.environ.setdefault("TB_MODELS", str(ROOT / "models"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from turingbench.origin.classify import Detector, text_observation

    readers = {k: Detector(k, device) for k in ENGINES}
    records = []
    for identifier, row in items.items():
        for version in ("original", "blind", "feedback"):
            if version not in row:
                continue
            record = dict(id=identifier, version=version, sha256=digest(row[version]))
            for k, reader in readers.items():
                result = reader.predict(text_observation(row[version], row["domain"]), prior=0.5)
                if result["engine"] != k or result["domain"] != row["domain"]:
                    raise ValueError("Unexpected routing")
                record[k] = {field: result[field] for field in ("decision", "probability", "flags")}
                if k == "review" and version == "original" and row["side"] == "ai":
                    record["query"] = query(result)
            records.append(record)
    with out.open("x", encoding="utf8", newline="\n") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=f)


def verify(items, path):
    feedback = list(read(HERE / "feedback.jsonl"))
    prompts = {r["id"]: r for r in feedback}
    if len(feedback) != 16 or prompts.keys() != {i for i, r in items.items() if r["side"] == "ai"}:
        raise ValueError("Feedback coverage")
    records = {}
    for r in read(path):
        i, version = r["id"], r["version"]
        if (i, version) in records or r["sha256"] != digest(items[i][version]):
            raise ValueError("Duplicate or misaligned text")
        for k in ENGINES:
            p = r[k]["probability"]
            if not 0 <= p <= 1 or r[k]["decision"] not in STATES:
                raise ValueError("Invalid prediction")
        records[i, version] = r
    expected = {(i, v) for i, row in items.items() for v in ("original", "blind", "feedback") if v in row}
    if records.keys() != expected:
        raise ValueError("Prediction coverage")
    for i, q in prompts.items():
        row = records[i, "original"]
        original = dict(id=i, domain=items[i]["domain"], **row["query"])
        if original != q or not math.isclose(q["score"], row["review"]["probability"], abs_tol=0.000006):
            print(
                f"Warning: local inference differs from the feedback actually seen for {i}", file=sys.stderr
            )
    return records


def summary(items, records):
    for engine in ENGINES:
        for side, version in (("ai", "blind"), ("ai", "feedback"), ("human", "blind")):
            transitions = Counter()
            deltas = []
            for i, item in items.items():
                if item["side"] != side:
                    continue
                a, b = (records[i, v][engine] for v in ("original", version))
                transitions[a["decision"], b["decision"]] += 1
                deltas.append(b["probability"] - a["probability"])
            yield dict(
                engine=engine,
                source=side,
                edit=version,
                n=len(deltas),
                median_pp=round(100 * median(deltas), 3),
                lower=sum(p < 0 for p in deltas),
                transitions={a: {b: transitions[a, b] for b in STATES} for a in STATES},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, metavar="NEW_FILE", help="Use local weights and write fresh predictions."
    )
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = p.parse_args()
    items = samples()
    if args.run:
        score_all(items, args.run, args.device)
    results = verify(items, args.run or HERE / "results.jsonl")
    print(json.dumps(list(summary(items, results)), ensure_ascii=False, indent=2))
