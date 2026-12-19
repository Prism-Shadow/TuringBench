"""Additive scoring and a bounded, checkable evidence vocabulary shared by training and inference."""

from __future__ import annotations

import math
from bisect import bisect_right

BASE = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CUES = "ABCDEFGH"
EMPTY = "X"
LABELS = "RM"  # real, model
VERSION = "paired-evidence-v1"
INSTRUCTION = (
    "正值支持模型，负值支持人类，@后为分位档。按强度取两项正证、两项反证，不足填X。最后判R人类或M模型。"
)


def sigmoid(score):
    return 1 / (1 + math.exp(-max(-50, min(50, float(score)))))


def calibrated(raw, cal, prior=0.5):
    if not 0 < prior < 1 or not math.isfinite(raw):
        raise ValueError("Need a finite score and a prior strictly between zero and one")
    logit = cal["offset"] + cal["slope"] * raw
    return sigmoid(logit + (math.log(prior) - math.log1p(-prior)))


def contributions(ref, x):
    """Evaluate one training-derived piecewise-constant term per feature."""
    for term in ref["terms"]:
        j = term["index"]
        i = bisect_right(term["cuts"], x[j])
        yield term, i, term["effect"][i]


def score(ref, x):
    return ref["intercept"] + math.fsum(v for _, _, v in contributions(ref, x))


def select(ref, x):
    """Reserve room for counter-evidence even when its strength is relatively small."""
    ranked = sorted(contributions(ref, x), key=lambda t: (-abs(t[2]), t[0]["index"]))
    ranked = [v for v in ranked if round(v[2] * 100) != 0]
    ids = set()
    for sign in (1, -1):
        ids.update([t["index"] for t, _, v in ranked if sign * v > 0][:2])
    for t, _, _ in ranked:
        if len(ids) == len(CUES):
            break
        ids.add(t["index"])
    by_column = sorted((v for v in ranked if v[0]["index"] in ids), key=lambda v: v[0]["index"])
    return by_column


def table(ref, x):
    """Store only ordinal bin, column and rounded contribution, never a label or a reference answer."""
    rows = select(ref, x)
    values = [[term["index"], term["decile"][i], int(round(w * 100))] for term, i, w in rows]
    residual = round(100 * score(ref, x)) - sum(v[-1] for v in values)
    return {"cells": values, "rest": residual}


def eligible_codes(problem, prefix):
    k = len(prefix)
    if k == 4:
        return LABELS
    if k > 4:
        raise ValueError("Output complete")
    sign = 1 if k < 2 else -1
    possible = [
        CUES[i]
        for i, (_, _, weight) in enumerate(problem["cells"])
        if sign * weight > 0 and CUES[i] not in prefix
    ]
    return "".join(possible) or EMPTY


def target(problem):
    result = ""
    for _ in range(4):
        allowed = eligible_codes(problem, result)
        result += max(allowed, key=lambda c: 0 if c == EMPTY else abs(problem["cells"][CUES.index(c)][2]))
    return result


def prompt(problem, label, columns):
    """Qwen role tokens are fixed. All variable text here comes from the local schema."""
    parts = [f"<|im_start|>user\n{INSTRUCTION}\n{label}"]
    for k, (j, q, value) in enumerate(problem["cells"]):
        parts.append(f"{CUES[k]} {columns[j]}@{q}{value:+d}")
    parts.append(f"余项{problem['rest']:+d}<|im_end|>\n<|im_start|>assistant\n依据")
    return "\n".join(parts)


def explain(ref, x, codes, schema):
    """Expose measured signals and fitted effects. The LLM need not invent numerical justifications."""
    problem = table(ref, x)
    pool = select(ref, x)
    prefix = ""
    if len(codes) != 4:
        raise ValueError("Expect two supporting and two opposing slots")
    reasons = {"for_model": [], "against_model": []}
    for c in codes:
        if c not in eligible_codes(problem, prefix):
            raise ValueError("Unverifiable or repeated evidence")
        prefix += c
        if c == EMPTY:
            continue
        term, i, effect = pool[CUES.index(c)]
        col = term["index"]
        key = schema["columns"][col]
        h, a = term["support"][i]
        entry = dict(
            key=key,
            measurement=schema["description"][key],
            value=x[col],
            effect=round(effect, 4),
            training_bin=[
                term["cuts"][i - 1] if i > 0 else None,
                term["cuts"][i] if i < len(term["cuts"]) else None,
            ],
            human_frequency=round(h / ref["pairs"], 5),
            model_frequency=round(a / ref["pairs"], 5),
            training_counts=[h, a],
        )
        reasons["for_model" if effect > 0 else "against_model"].append(entry)
    return reasons
