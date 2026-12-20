"""Build the stand-alone offline score reader and inspect a four-track score from the command line."""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import io
import json
import math
from pathlib import Path

from .catalog import load_json
from .chorale_archive import BASE, PANEL, records
from .chorale_measure import TABLE
from .chorale_score import NAMES, analyze, excerpt, melody, midi_score, vector
from .common import dump

VIEW = Path(__file__).parent / "view"
DEST = BASE / "listen.html"
LABELS = (
    "平行五度或同度、八度",
    "声部交叉",
    "上三声部间距偏宽",
    "上三声部大跳",
    "外声部反向",
    "格间换音",
    "女高音域",
    "四声部齐换",
)
TRAINED = ("ks", "coco")
MODEL_NAMES = ("KS_Chorus", "Coconet")


def fold_map():
    with TABLE.open("r", encoding="utf8", newline="") as f:
        return {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}


def phrases(voice):
    steps = melody(voice)
    return {steps[i : i + 12] for i in range(max(1, len(steps) - 11))}


def match_folds(voice):
    patterns = phrases(voice)
    folds = fold_map()
    return sorted(
        {folds[r["id"]] for r in records() if "satb" in r and patterns.intersection(phrases(r["satb"][0]))}
    )


def decomposition(model, x):
    terms = [
        b * (a - m) / sd for a, m, sd, b in zip(x, model["mean"], model["sd"], model["beta"][1:], strict=True)
    ]
    return [model["beta"][0], *terms]


def explain(models, selected, x):
    terms = [decomposition(models[i], x) for i in selected]
    terms = [sum(t) / len(terms) for t in zip(*terms, strict=True)]
    return dict(
        intercept=terms[0],
        contributions=dict(zip(NAMES, terms[1:], strict=True)),
        score=1 / (1 + math.exp(-sum(terms))),
    )


def flags(p, q):
    if min(p, q) >= 0.8:
        return "两个比较均偏向生成侧"
    if max(p, q) <= 0.2:
        return "两个比较均偏向历史侧"
    if min(p, q) <= 0.2 and max(p, q) >= 0.8:
        return "两个比较方向相反，保留意见"
    return "证据不足，保留意见"


def inspect(data):
    voices = midi_score(data)
    answer = excerpt(voices)
    if not answer:
        raise ValueError("无法取得连续 24 拍无休止的四声部片段")
    start, clip = answer
    counts, events = analyze(clip)
    x = vector(counts)
    known = match_folds(clip[0])
    result = dict(
        start=start,
        matched_folds=known,
        measurements=dict(zip(NAMES, LABELS, strict=True)),
        counts=counts,
        flags=events,
        note="仅适用于四四拍四声部合唱曲。两组来源各占一半，分数未经外部校准。",
    )
    if not counts["change"][0] or not counts["parallel"][1]:
        result["conclusion"] = "没有可供比较的双声部同时换音，保留意见"
        return result
    if len(known) > 1:
        result["conclusion"] = "旋律同时匹配多个分折，没有独立比较，保留意见"
        return result
    refs = load_json(BASE / "summary.json")["all"]["models"]
    models = {k: explain(refs[k], known or range(5), x) for k in TRAINED}
    result.update(models=models, conclusion=flags(*(models[k]["score"] for k in TRAINED)))
    return result


def package():
    folds = fold_map()
    web = io.BytesIO()
    total = 0
    with gzip.GzipFile(fileobj=web, mode="wb", mtime=0, filename="", compresslevel=7) as packed:
        for item in records():
            if "satb" not in item:
                continue
            code = base64.b64encode(b"".join(bytes(v) for v in item["satb"])).decode("ascii")
            values = [
                item["id"],
                folds.pop(item["id"]),
                item["start"],
                item.get("section"),
                item.get("votes", [None])[-1],
                code,
            ]
            packed.write((dump(values) + "\n").encode("utf8"))
            total += 1
    if folds:
        raise ValueError("Missing embedded scores")
    summary = load_json(BASE / "summary.json")["all"]
    if total != summary["n"]:
        raise ValueError("Record count differs")
    meta = dict(
        size=total,
        markings=load_json(BASE / "historical-flags.json"),
        panels=PANEL,
        variables=NAMES,
        labels=LABELS,
        trained=TRAINED,
        models=summary["models"],
        names=MODEL_NAMES,
        ranking={k: v["auc"]["value"] for k, v in summary["ranking"].items()},
    )
    return meta, base64.b64encode(web.getvalue()).decode("ascii")


def build():
    data, payload = package()
    html = (VIEW / "listen.html").read_text(encoding="utf8")
    for token, replacement in {
        "@@CSS@@": (VIEW / "listen.css").read_text(encoding="utf8"),
        "@@META@@": dump(data).replace("<", r"\u003c"),
        "@@DATA@@": payload,
        "@@READER@@": (VIEW / "chorale.js").read_text(encoding="utf8"),
        "@@AUDIO@@": (VIEW / "listen.js").read_text(encoding="utf8"),
    }.items():
        if html.count(token) != 1:
            raise ValueError("Broken template")
        html = html.replace(token, replacement)
    DEST.write_text(html, encoding="utf8", newline="\n")
    print("songs", data["size"], "bytes", DEST.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--midi", type=Path)
    args = parser.parse_args()
    if args.midi:
        if args.midi.stat().st_size > 2_000_000:
            parser.error("MIDI 超过 2 MB")
        try:
            print(json.dumps(inspect(args.midi.read_bytes()), ensure_ascii=False, indent=2))
        except ValueError as err:
            parser.error(str(err))
    else:
        build()
