"""Shared content checks, provenance and source-balanced generation rosters."""

import re
from collections import Counter

from core import (
    CODEX,
    DATA,
    WORK,
    canon,
    dump,
    index,
    normalize,
    read,
    require,
    sha,
    size,
    uid,
)
from direct import DIRECT
from engine import MEDIUM, SMALL

PHASES = {"control": SMALL, "repair": SMALL, "revision": SMALL, "transfer": MEDIUM, "alternate": MEDIUM}
RETRY = {"repair": "control", "alternate": "transfer"}
CONTROLS = ("control", "repair", "extended")


def ledger(phase):
    return WORK / f"generation_{phase}.jsonl"


def identity(phase, sid):
    return uid("writer-v1", phase, sid)


def strip_markup(text):
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"(?s)```.*?```", "", text)
    text = re.sub(r"(?m)^ *#{1,6}.*$", "", text)
    text = re.sub(r"(?m)^ *(?:[-*+•]|(?:\(?\d+[.)、])) +", "", text)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    text = re.sub(r"(?i)^\s*(?:标题|题目|正文|title|article|essay)\s*[:：].*?\n", "", text)
    text = re.sub(r"(?m)^\s*(?:---+|===+)\s*$", "", text)
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    text = normalize(text)
    parts = text.split("\n\n")
    if len(parts) > 3 and len(parts[0]) < 55 and not re.search(r"[.。;；?!？！:：,，]", parts[0]):
        parts = parts[1:]
    return "\n\n".join(parts).strip()


def chunks(text, n):
    return {text[k : k + n] for k in range(len(text) - n + 1)}


def diagnostics(text, r):
    lang = r["lang"]
    n = size(text, lang)
    ratio = n / r["units"]
    s = canon(text)
    k = 17 if lang == "zh" else 34
    grams = chunks(s, k)
    repeats = 1 - len(grams) / max(1, len(s) - k + 1)
    source = canon(r["text"])
    shared = len(grams & chunks(source, k)) / max(1, len(grams))
    long_copy = bool(shared and any(s[i : i + 3 * k] in source for i in range(0, len(s) - 3 * k + 1, 3)))
    bad = []
    if (
        n
        < (
            {"zh-essay": 350, "zh-fiction": 350, "zh-tutorial": 220, "en-blog": 170, "en-proposal": 170}[
                r["domain"]
            ]
        )
    ):
        bad.append("too_short")
    if not 0.48 <= ratio <= 1.7:
        bad.append("length")
    if sum(len(p) > 24 for p in text.split("\n\n")) < 3:
        bad.append("paragraphs")
    if (lang == "zh" and n < 0.43 * len(text)) or (
        lang == "en" and (size(text, "zh") > 12 or sum(c.isalpha() for c in text) < 0.52 * len(text))
    ):
        bad.append("script")
    if re.search(
        r"(?i)(?:<\||<think|```|https?://|www\.|[\w.]+@[\w.]+\.[a-z]+|\d{12,}|作为(?:一名|一个)?(?:AI|人工智能|语言模型)|as an? (?:ai|language model)|unable to (?:write|provide)|(?:^|\n)(?:here(?: is|'s) (?:a |the )|以下是(?:一篇|根据)|好的[，。]|当然[，!！])|\ufffd|\x00)",
        text,
    ):
        bad.append("artifact")
    if text and text[-1] not in "。.?!？！…—;；）)]\"'》」":
        bad.append("unfinished")
    if repeats > 0.105:
        bad.append("repeat")
    if shared > 0.06 or long_copy:
        bad.append("overlap")
    return dict(
        units=n, ratio=round(ratio, 4), repeated=round(repeats, 5), shared=round(shared, 5), issues=bad
    )


def make_record(r, t, phase, job_id, model, raw, receipt, body=None):
    text = normalize(body) if body is not None else strip_markup(raw)
    stats = diagnostics(text, r)
    if receipt.get("stopped") is False:
        stats["issues"].append("token_limit")
    return dict(
        id=job_id,
        source_id=t["id"],
        phase=phase,
        model=model,
        raw=raw,
        raw_sha256=sha(raw),
        text=text,
        text_sha256=sha(text),
        task_sha256=sha(dump(t)),
        receipt=receipt,
        check=stats,
        accepted=not stats["issues"],
    )


def session_records(rows, tasks):
    if not DIRECT.exists():
        return
    for item in read(DIRECT):
        sid = item["source_id"]
        require(
            item["model"] == CODEX
            and item["card"] == tasks[sid]
            and item["task_sha256"] == sha(dump(tasks[sid])),
            "session card changed",
        )
        require(
            item["raw_sha256"] == sha(item["raw"]) and item["text"] == normalize(item["raw"]),
            "authored text drift",
        )
        yield make_record(
            rows[sid],
            tasks[sid],
            "session",
            item["id"],
            CODEX,
            item["raw"],
            {k: item[k] for k in ["channel", "model_basis", "imported_utc", "instructions", "batch_index"]},
            item["text"],
        )


def approved(phases):
    keep = {}
    for phase in phases:
        if not ledger(phase).exists():
            continue
        for x in read(ledger(phase)):
            if x["accepted"]:
                require(x["source_id"] not in keep, "duplicate accepted attempts")
                keep[x["source_id"]] = x
    return keep


def feedback_input():
    return DATA / "revision_requests.jsonl"


def eligible(phase, rows, tasks):
    ids = set(tasks) & set(rows)
    if phase == "revision":
        todo = index(feedback_input(), "source_id")
        require(all(rows[k]["split"] == "train" for k in todo), "revision must use training only")
        return set(todo)
    if phase in ("transfer", "alternate"):
        ids = {k for k in ids if rows[k]["split"] == "test"}
    if phase in RETRY:
        prev = ledger(RETRY[phase])
        if prev.exists():
            ids &= {x["source_id"] for x in read(prev) if not x["accepted"]}
        else:
            return set()
    return ids


def audit(rows):
    return dict(
        total=len(rows),
        accepted=sum(r["accepted"] for r in rows),
        failures=dict(Counter(k for r in rows for k in r["check"]["issues"])),
        input_tokens=sum(r["receipt"].get("input_tokens", 0) for r in rows),
        output_tokens=sum(r["receipt"].get("output_tokens", 0) for r in rows),
    )
