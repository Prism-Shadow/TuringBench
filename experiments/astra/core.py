"""Shared local dataset paths, deterministic I/O and content units. No network access."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = Path(os.environ.get("TB_ASTRA_LAB", ROOT.parent / "lab")).resolve()
OUT = Path(os.environ.get("TB_ASTRA_OUT", ROOT.parent / "outputs/TuringBench-Astra")).resolve()
DATA = OUT / "data"
WORK = OUT / "work"
SOURCES = DATA / "sources.jsonl.gz"
TASKS = DATA / "tasks.jsonl"
CODEX = "gpt-6.3-astra"
BASE = "Qwen3-0.6B"
BASE_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
LOCALES = {
    "zh-essay": "中国现代散文",
    "zh-fiction": "中文短篇小说",
    "zh-tutorial": "中文算法教程",
    "en-blog": "English engineering blog",
    "en-proposal": "English design proposal",
}
SPLITS = ("train", "dev", "cal", "test")
SEED = 602024
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def sha(s):
    return hashlib.sha256(s if isinstance(s, bytes) else s.encode("utf8")).hexdigest()


def uid(*parts):
    return sha(dump(parts))[:24]


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as e:
                raise ValueError(f"Corrupt JSONL {path.name} line {n}") from e


def index(path, key="id"):
    rows = {}
    for x in read(path):
        if x[key] in rows:
            raise ValueError(f"Duplicate {key}={x[key]} in {path}")
        rows[x[key]] = x
    return rows


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def write(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = body if isinstance(body, bytes) else body.encode("utf8")
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=6, mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n")


def save_rows(path, rows):
    write(path, "".join(dump(r) + "\n" for r in rows))


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        f.write((dump(row) + "\n").encode("utf-8"))
        f.flush()


def require(test, message):
    if not test:
        raise ValueError(message)


def weights(name):
    model = LAB / "models" / name
    if not model.exists():
        model = ROOT / "models" / name
    if name == BASE and os.environ.get("TB_ASTRA_BASE"):
        model = Path(os.environ["TB_ASTRA_BASE"]).resolve()
    require((model / "config.json").is_file(), f"Missing local weights: {name}")
    if name == BASE:
        if (model / "meta.json").exists():
            require(load(model / "meta.json")["sha"] == BASE_REV, "Unexpected Qwen snapshot")
        else:
            require(
                hash_file(model / "model.safetensors")
                == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
                "The Qwen3-0.6B weight file differs from the training snapshot",
            )
    return model


HAN = re.compile(r"[\u3400-\u9fff]")
EN = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*|\d+(?:[.]\d+)?")


def size(text, lang):
    return len((HAN if lang == "zh" else EN).findall(text))


def canon(text):
    return "".join(c.casefold() for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def normalize(text):
    """Apply the same layout, punctuation and whitespace handling to either source."""
    trans = str.maketrans(
        {
            "‘": "'",
            "’": "'",
            "“": '"',
            "”": '"',
            "–": "—",
            "‑": "-",
            "\u3000": " ",
            "\u200b": "",
            "\ufeff": "",
            "…": "...",
        }
    )
    x = unicodedata.normalize("NFC", text).translate(trans).replace("\r", "\n")
    parts = []
    for p in x.split("\n"):
        p = " ".join(p.split())
        if p:
            p = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", p)
            parts.append(p)
    return "\n\n".join(parts)


def describe(rows):
    from collections import Counter

    return {k: dict(Counter(r[k] for r in rows)) for k in ("domain", "split", "lang")}
