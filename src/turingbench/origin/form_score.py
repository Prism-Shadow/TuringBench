"""Character-class sequences. No literal words or numeric values in the format vocabulary."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from itertools import groupby

from .catalog import ARTIFACTS, RESULTS, load_json, sha256
from .common import read
from .evidence import calibrated, sigmoid

DIRECTORY = ARTIFACTS / "form"
OUT = RESULTS / "form"
VERSION = "sequence-check-v1"
KINDS = ("shape", "characters")
MAX_TERMS = 32_768
MIN_GROUPS = 5
PUNCT = frozenset(".,!?;:…。，、！？；：—–-*()[]{}<>《》〈〉（）“”‘’「」『』【】‥'\"/\\#%％~～_·+&=…")
OPEN, END = "\x02", "\x03"
TYPES = {
    OPEN: "开头",
    END: "末尾",
    "H": "汉字",
    "U": "大写",
    "L": "小写",
    "D": "数字",
    "A": "其他字母",
    "S": "空白",
    "X": "其他符号",
}


def glyph(ch):
    if ch in PUNCT:
        return ch
    if "\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff" or "\U00020000" <= ch <= "\U000323af":
        return "H"
    if ch.isnumeric():
        return "D"
    if "A" <= ch <= "Z":
        return "U"
    if "a" <= ch <= "z":
        return "L"
    if ch.isalpha():
        return "A"
    if ch.isspace():
        return "S"
    return "X"


def project(text, kind):
    if kind not in KINDS or OPEN in text or END in text:
        raise ValueError("Unknown sequence type or unexpected control character")
    return OPEN + ("".join(map(glyph, text)) if kind == "shape" else text) + END


def counts(text, kind):
    s = project(text, kind)
    return Counter(s[i : i + n] for n in range(1 if kind == "shape" else 2, 6) for i in range(len(s) - n + 1))


def components(text, kind, vocab):
    active = {k: (1 + math.log(v)) * vocab[k] for k, v in counts(text, kind).items() if k in vocab}
    if not active:
        return {}
    norm = math.sqrt(math.fsum(a * a for a in active.values()))
    return {k: v / norm for k, v in active.items()}


def explain(term):
    words = []
    for letter, chunk in groupby(term):
        n = len(list(chunk))
        named = TYPES.get(letter, f"「{letter}」")
        words.append(named + (f" × {n}" if n > 1 else ""))
    return " · ".join(words)


@lru_cache(maxsize=12)
def parameters(d):
    from .writing import TEXT_DOMAINS

    if d not in TEXT_DOMAINS:
        raise ValueError("Format reference only applies to known text domains")
    file = DIRECTORY / f"{d}.jsonl.gz"
    spec = load_json(OUT / d / "fit.json")
    params = spec["parameters"]["shape"]
    if spec["version"] != VERSION or spec["domain"] != d or params["sha256"] != sha256(file):
        raise ValueError("Invalid format vocabulary")
    idf = {}
    weights = {}
    for record in read(file):
        key = record["term"]
        if not 1 <= len(key) <= 5 or key in idf or set(key) - PUNCT - set(TYPES):
            raise ValueError("Invalid literal in format vocabulary")
        idf[key] = record["idf"]
        weights[key] = record["w"]
    if len(idf) != params["features"]:
        raise ValueError("Format vocabulary length changed")
    return idf, weights, params


@lru_cache(maxsize=1)
def cohorts():
    report = load_json(OUT / "report.json")
    if report["version"] != VERSION:
        raise ValueError("Rebuild format evaluation")
    return report["cohorts"]


NOTE = (
    "仅按字符类型与标点另算，未参与上方判断。它仍能辨别字数和排版习惯。"
    "两种读数可能使用相同线索，不能相加或相减来推断内容来源。"
)
MASK = dict(H="□", U="A", L="a", D="0", A="◇", S="␣", X="○")


def inspect(d, problem, prior):
    """Do not include text, lexical hashes, vocabulary indices or input-derived filenames."""
    text = "".join(problem["parts"])
    vocab, w, item = parameters(d)
    counts_by_term = counts(text, "shape")
    vector = components(text, "shape", vocab)
    cfg = item["calibration"]
    raw = item["intercept"] + math.fsum(w[k] * v for k, v in vector.items())
    p = calibrated(raw, cfg, prior)
    offset = cfg["offset"] + cfg["slope"] * item["intercept"] + math.log(prior) - math.log1p(-prior)
    effects = {k: cfg["slope"] * w[k] * v for k, v in vector.items()}
    terms = []
    chosen = set()
    for sign in (1, -1):
        keys = sorted(
            (k for k, v in effects.items() if sign * v > 1e-8), key=lambda k: (-sign * effects[k], k)
        )
        for k in keys[:3]:
            terms.append(dict(pattern=explain(k), count=counts_by_term[k], contribution=effects[k]))
            chosen.add(k)
    rest = math.fsum(v for k, v in effects.items() if k not in chosen)
    if not math.isclose(
        p, sigmoid(offset + rest + math.fsum(t["contribution"] for t in terms)), abs_tol=1e-12
    ):
        raise ValueError("Reconstruction mismatch")
    scores = cohorts()["held-" + d]["native"]
    base = scores["models"]["ai"]["shape"]
    warning = ""
    if d == "context-recall":
        travel = cohorts()["service"]["native"]["models"]["qwen9-standard"]["shape"]
        warning = (
            f"另批中文咨询与 Qwen3.5 比较时，单看格式的 AUC 只有 {travel['auc']['estimate']:.4f}。"
            "请勿用这项分数给客服回复归因。"
        )
    return dict(
        probability=p,
        prior=prior,
        preview="".join(MASK.get(g, g) for g in map(glyph, text[:96])),
        characters=len(text),
        clipped=bool(problem["clipped"]),
        terms=terms,
        active=len(effects),
        remainder=rest,
        intercept=offset,
        warning=warning,
        note=NOTE,
        n=scores["n"],
        groups=scores["groups"],
        auc=base["auc"]["estimate"],
        interval=base["auc"]["interval"],
    )
