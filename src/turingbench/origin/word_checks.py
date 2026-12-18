"""Local tests of phrases, chosen by training frequencies before seeing any model output."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from . import peers, segments, writing
from .evidence import CUES, calibrated

TAG = "word-check-v1"
FLOOR = 0.05
LABELS = {
    "opposition": "转折用语",
    "reason": "因果连接词",
    "hedge": "不确定措辞",
    "emphasis": "强化语气词",
    "condition": "条件词",
    "specific": "举例标记",
    "conclusion": "总结标记",
    "advice": "建议用语",
    "affect": "情绪词",
    "sense": "感官或动作词",
    "generic": "通用评价短语",
    "filler": "口语填充词",
    "refusal": "否定或拒绝措辞",
    "apology": "致歉或安慰短语",
    "humor": "笑声标记",
    "structure": "篇章过渡语",
    "self_mark": "模型自述样式",
}
RULES = {k: writing.SELF if k == "self_mark" else writing.RULES[k] for k in LABELS}
LETTER = r"[A-Za-z]+(?:'[A-Za-z]+)*"
EN = re.compile(rf"{LETTER}(?:\s+{LETTER}){{0,3}}")
ZH = re.compile(r"[\u3400-\u9fff]{2,4}")
DIRECTIONS = {"model": 1, "human": -1}
CRITERIA = {
    "target": "单独删词",
    "control": "与另删对照比较",
    "fragment": "删除整段",
    "replay": "以首次读数复核删词和删段",
}
NOTE = (
    "候选由同领域、相近文字系统和篇幅的训练材料选出。比例指含有这一类措辞的材料，"
    "不代表单个词的频率。另删同段等字词数的一处作对照。两处各自从原文删除，保持段号与原校准参数。"
    "试删也会改变语法、分词和语义。通过核对只表示本次得分对该处敏感，不能认定谁写了这个词。"
)


def conditions(d, x):
    cols = peers.training(d)[0]
    return peers.script(x[cols["han"]], x[cols["latin"]]), int(x[cols["units"]])


@lru_cache(maxsize=2048)
def frequencies(d, script, n):
    cols, _, pairs = peers.training(d)
    _, _, ids, counts = peers.subset(d, script, n)
    m, g = len(ids), len(counts)
    if n < peers.MIN_UNITS or m < peers.MIN_PAIRS or g < peers.MIN_GROUPS:
        return {}
    out = {}
    for key in LABELS:
        i = cols[key]
        human = model = 0
        gap = Counter()
        for j in ids:
            group, h, q = pairs[j]
            left, right = int(h[i] > 0), int(q[i] > 0)
            human += left
            model += right
            gap[group] += right - left
        delta = (model - human) / m
        gd = math.fsum(gap[k] / v for k, v in counts.items()) / g
        strength = min(abs(delta), abs(gd))
        if delta * gd > 0 and strength >= FLOOR:
            out[key] = dict(
                human=human,
                model=model,
                pairs=m,
                groups=g,
                group_gap=gd,
                strength=strength,
                direction="model" if delta > 0 else "human",
            )
    return out


def shape(value):
    if ZH.fullmatch(value):
        return "han", len(value)
    if EN.fullmatch(value) and len(value) >= 3:
        return "latin", len(value.split())
    return None


def cut(text, start, end):
    left, right = text[:start], text[end:]
    if right[:1].isspace() and (not left or left[-1:].isspace()):
        right = right[1:]
    elif left[-1:].isspace() and (not right or right[0] in ".,?!;:。！？；：，"):
        left = left[:-1]
    return left + right


def legal(text, a, b, units):
    shortened = cut(text, a, b)
    return (
        "<|" not in shortened
        and "|>" not in shortened
        and len(writing.TOKEN.findall(shortened)) == units
        and units >= 2
    )


def find_control(text, spans, a, b, kind):
    words = list(writing.TOKEN.finditer(text))
    n = kind[1]
    rest = len(words) - n
    if not legal(text, a, b, rest):
        return None
    forbidden = [(i, j) for i, j, k in spans]

    def boundaries(i, j):
        return (not text[:i].strip(), not text[j:].strip())

    before = boundaries(a, b)
    candidates = []
    for idx in range(rest + 1):
        i = words[idx].start()
        j = words[idx + n - 1].end()
        if shape(text[i:j]) != kind or any(i < y and j > x for x, y in forbidden):
            continue
        if not legal(text, i, j, rest):
            continue
        delta = sum(x != y for x, y in zip(before, boundaries(i, j), strict=True))
        candidates.append((delta, abs((j - i) - (b - a)), abs(i - a), i, j))
    if not candidates:
        return None
    diff, gap, _, i, j = min(candidates)
    return dict(start=i, end=j, boundary_mismatches=diff, char_gap=gap)


def select(problem, stats):
    if not stats or len(problem["parts"]) < 2:
        return []
    candidates = []
    for index, text in enumerate(problem["parts"]):
        spans = [(m.start(), m.end(), k) for k, v in RULES.items() for m in v.finditer(text)]
        for a, b, k in spans:
            if k not in stats or (
                k == "specific" and text[a:b].startswith("以") and text[a:b].endswith("为例")
            ):
                continue
            kind = shape(text[a:b])
            if kind:
                candidates.append((-stats[k]["strength"], index, a, k, b, kind, spans))
    output = {}
    for _, index, a, k, b, kind, spans in sorted(candidates):
        sign = stats[k]["direction"]
        if sign in output:
            continue
        text = problem["parts"][index]
        other = find_control(text, spans, a, b, kind)
        if other is None:
            continue
        c, e = other["start"], other["end"]
        info = dict(
            category=k,
            direction=sign,
            fragment=CUES[index],
            script=kind[0],
            units=kind[1],
            char_gap=other["char_gap"],
            boundary_mismatches=other["boundary_mismatches"],
        )

        def change(start, end, index=index, text=text):
            parts = problem["parts"].copy()
            parts[index] = cut(text, start, end)
            return dict(problem, parts=parts)

        output[sign] = dict(
            meta=info,
            target=text[a:b],
            control=text[c:e],
            frequency=stats[k],
            problems=[change(a, b), change(c, e), segments.drop(problem, index)],
        )
        if len(output) == 2:
            break
    return list(output.values())


def candidates(d, x, problem):
    return select(problem, frequencies(d, *conditions(d, x)))


def assessment(sign, original, base, readings, old_drop=None):
    target, control, whole = readings
    if old_drop is None:
        old_drop = whole
    if sign not in (-1, 1) or not all(
        math.isfinite(z) for z in (original, base, target, control, whole, old_drop)
    ):
        raise ValueError("Invalid controlled comparison")
    cue = sign * (base - target)
    comparison = sign * (control - target)
    paragraph = sign * (base - whole)
    replay = min(sign * (original - target), sign * (original - old_drop))
    changes = dict(target=cue, control=comparison, fragment=paragraph, replay=replay)
    failures = [k for k, v in changes.items() if v < segments.MIN_CHANGE]
    stable = abs(base - original) < segments.MIN_CHANGE
    return dict(
        passed=not failures,
        highlight=not failures and stable,
        stable=stable,
        failures=failures,
        changes=changes,
        repeated_difference=base - original,
    )


def status(outcome):
    if outcome["passed"]:
        result = "通过四项删改核对"
    else:
        failed = "、".join(CRITERIA[k] for k in outcome["failures"])
        reason = "试删目标后的变化与预期相反。" if outcome["changes"]["target"] < 0 else ""
        result = reason + failed + "未达到预期的变化幅度"
    if not outcome["stable"]:
        result += "。未删原稿的两次读数相差较大，不列为主要线索"
    return result


def inspect(items, original, base, runs, codes, baseline_drops, cal, prior):
    observations = []
    for item, values in zip(items, runs, strict=True):
        meta = item["meta"]
        side = meta["direction"]
        letter = meta["fragment"]
        z = DIRECTIONS[side]
        outcome = assessment(z, original, base, values, baseline_drops[CUES.index(letter)])
        observations.append(
            dict(
                **meta,
                **outcome,
                target=item["target"],
                control=item["control"],
                cohort=item["frequency"],
                title=LABELS[meta["category"]],
                suggested=(letter, z) in segments.signed(codes),
                without=calibrated(values[0], cal, prior),
                placebo=calibrated(values[1], cal, prior),
                status=status(outcome),
            )
        )
    return dict(
        tests=observations, note=NOTE, threshold=segments.MIN_CHANGE, base=calibrated(base, cal, prior)
    )


def examine(detector, d, x, problem, codes, original, drops, cal, prior):
    from .decoder import predict

    items = candidates(d, x, problem)
    if not items:
        return None
    trials = [problem, *(q for v in items for q in v["problems"])]
    results = predict(detector.model, detector.codec, d, trials, detector.device, 8)
    base, *raw = [r["margin"] for r in results]
    return inspect(
        items, original, base, [raw[i : i + 3] for i in range(0, len(raw), 3)], codes, drops, cal, prior
    )
