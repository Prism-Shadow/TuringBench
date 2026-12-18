"""Read pairs of human-written contrasts without showing both versions together."""

from __future__ import annotations

import argparse
from functools import lru_cache

from . import rotations, twins
from .agent_policy import revision
from .catalog import load_json, sha256
from .common import read, uid
from .referent_tasks import MODELS

REV = "cue-contrast-v1"
MODES = ("full", "cue")
ZH = "阅读下文，选择符合语境的答案。仅回复选项字母。"
ZH_CUE = "原题省略了上下文。只给出变化的词，用词语搭配推测原题的正确选项。仅回复选项字母。"
EN = "Choose the option that best fills the blank (_) in the sentence. Reply only with the option letter."
EN_CUE = "Only the changing words of a fill-in-the-blank sentence remain. Guess the intended answer from these words. Reply only with the option letter."


def labels():
    idx = load_json(twins.INDEX)
    if (
        idx["version"] != twins.VERSION
        or idx["sources"] != twins.HASHES
        or idx["labels"] != sha256(twins.LABELS)
    ):
        raise ValueError("Check twin archive")
    data = list(read(twins.LABELS))
    if sorted({r["pair"] for r in data}) != [r["pair"] for r in data]:
        raise ValueError("Missing pairs")
    for k in twins.SECTIONS:
        part = [r for r in data if r["section"] == k]
        if idx["counts"][k] != len(part) or idx["groups"][k] != len({q["group"] for q in part}):
            raise ValueError("Mismatched sample counts")
    for v in data:
        if (
            v["section"] not in twins.SECTIONS
            or sorted(v["y"]) != [0, 1]
            or len(v["lengths"]) != 2
            or min(v["lengths"]) < 0
            or max(v["lengths"]) < 1
        ):
            raise ValueError("Invalid pair labels")
    return data


def present(q, mode):
    if mode not in MODES or len(q["versions"]) != 2 or len(set(q["options"])) != 2:
        raise ValueError("Need two members and two distinct options")
    a, b = q["options"]
    result = []
    for side in q["versions"]:
        if q["zh"]:
            body = (
                ZH + "\n" + side["text"] + "\n" + side["question"]
                if mode == "full"
                else ZH_CUE + "\n“" + side["cue"] + "”"
            )
            end = "选项字母："
        else:
            body = EN + "\n" + side["text"] if mode == "full" else EN_CUE + '\n"' + side["cue"] + '"'
            end = "Letter:"
        for x, y in ((a, b), (b, a)):
            result.append(f"{body}\nA. {x}\nB. {y}\n{end}")
    return result


def requests():
    if sha256(twins.INPUTS) != load_json(twins.INDEX)["queries"]:
        raise ValueError("Original texts are missing or changed")
    for item, q in zip(labels(), read(twins.INPUTS), strict=True):
        if (
            q["pair"] != item["pair"]
            or q["zh"] != (item["section"] == "zh")
            or set(q) != {"pair", "versions", "options", "zh"}
        ):
            raise ValueError("Invalid link to private original")
        for goal in MODES:
            yield q, goal


@lru_cache(maxsize=3)
def base(name):
    return uid(REV, revision(name), EN, EN_CUE, ZH, ZH_CUE, load_json(twins.INDEX)["queries"])


def signature(name, q, goal):
    return uid(base(name), q["pair"], goal)


def check(row, name, q, goal):
    rotations.validate(row, q["pair"], goal, signature(name, q, goal), 2)


def predict(policy, name, pairs):
    return rotations.predictions(
        policy, name, pairs, present, lambda _: ((0, 1), (1, 0)) * 2, lambda v: v["pair"], signature, check
    )


def output(name):
    return twins.HOME / (name + ".jsonl.gz")


def results(name, items):
    expected = ((q, goal) for q in items for goal in MODES)
    data = {}
    for (q, goal), row in zip(expected, read(output(name)), strict=True):
        check(row, name, q, goal)
        data[q["pair"], goal] = row["scores"]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    rotations.run(args.model, list(requests()), twins.PRIVATE, output(args.model), check, predict)
