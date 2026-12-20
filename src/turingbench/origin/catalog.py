"""Shared on-disk schema. Lightweight consumers require only the standard library."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from .common import RELEASE, ROOT, read

DATA = RELEASE / "data"
ARTIFACTS = RELEASE / "model"
RESULTS = RELEASE / "results"
STUDIES = {
    "navigation": ("browser-exploration",),
    "workflows": ("desktop-workflow", "error-recovery", "interaction-pace"),
    "games": ("game-cooperation", "game-exploration"),
    "turntaking": ("proactive-speaking", "restraint"),
    "design": ("poster", "slide-aesthetics"),
    "chart": ("data-viz",),
    "ui": ("web-ui",),
    "editing": ("storyboard", "finished-video"),
    "text": (
        "personal-essay",
        "technical-blog",
        "architecture",
        "fiction",
        "localization",
        "copywriting",
        "empathy",
        "context-recall",
        "disagreement",
        "banter",
    ),
    "abstracts": ("abstract",),
    "speech": ("speech",),
    "cifake": ("photo-32",),
    "paired": ("photo",),
    "code": ("python",),
    "qa": ("open-qa",),
}
EXTRA = {
    "photo-32": "微型图像",
    "photo": "照片",
    "speech": "语音",
    "python": "Python 编程",
    "abstract": "学术摘要",
    "open-qa": "开放问答",
}
DOMAINS = sorted(d for domains in STUDIES.values() for d in domains)
CORE = [d for d in DOMAINS if d not in EXTRA]
IMAGES = set(STUDIES["design"] + STUDIES["chart"] + STUDIES["ui"] + ("photo", "photo-32"))
ACTIONS = set(STUDIES["navigation"] + STUDIES["games"] + STUDIES["turntaking"] + STUDIES["workflows"])
SINGLE = {
    "game-cooperation": "game-cooperation-stress",
    "slide-aesthetics": "slide-aesthetics-stress",
    "abstract": "abstract-stress",
    "personal-essay": "personal-essay-stress",
    "speech": "speech-full",
}


def domain_table():
    with (ROOT / "01_domains/domains.csv").open(encoding="utf-8-sig", newline="") as f:
        records = {r["领域ID"]: {"family": r["大类"], "label": r["问题领域"]} for r in csv.DictReader(f)}
    if set(records) != set(CORE) or len(records) != 24:
        raise ValueError("The frozen study and the domain list disagree")
    return {**records, **{k: {"family": "extension", "label": v} for k, v in EXTRA.items()}}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def schema(d):
    if d not in DOMAINS:
        raise ValueError("Unknown domain")
    return load_json(DATA / "schema" / f"{d}.json")


def matrix(d, splits=()):
    if d not in DOMAINS:
        raise ValueError("Unknown domain")
    return [r for r in read(DATA / f"{d}.jsonl.gz") if not splits or r["split"] in splits]


def vector(names, values):
    if set(values) != set(names):
        raise ValueError(f"Incorrect feature names: {set(values) ^ set(names)}")
    result = []
    for k in names:
        z = round(float(values[k]), 7)
        if not math.isfinite(z):
            raise ValueError("Undefined input statistic")
        result.append(int(z) if z.is_integer() else z)
    return result
