"""Measurements for one 4x7-character poem. Neither answer keys nor generator ids allowed at scoring."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

from . import verse_archive as a
from .catalog import load_json
from .common import uid

LABELS = (
    "用字在两组训练稿中的平均对数次数比",
    "训练稿没有的字占比",
    "用字在训练稿中的平均对数频次",
    "二字串的平均对数次数比",
    "未见二字串占比",
    "二字串的平均对数频次",
    "三字串的平均对数次数比",
    "未见三字串占比",
    "三字串的平均对数频次",
    "后三句的重复字数",
    "后三句的重复二字串数",
    "后三句中起句用字出现数",
    "同一列与更早句子重字的次数",
    "每行内相邻重字的次数",
    "每行内部的重复字数",
    "按本题要求押韵",
    "第二和第四句末字相同",
    "两个韵脚中查不到平声的字数",
    "两个韵脚中有多个平声部的字数",
    "后三句中能查到平声的字数",
    "第三句末字有平声读法",
    "偶数位的平声可能性在相邻句间变化次数",
)


def check(lines):
    if len(lines) != 4 or not all(a.NORMAL_LINE.fullmatch(p) for p in lines):
        raise ValueError("Expected four normalized lines with seven characters each")


def grams(lines, n):
    return [line[i : i + n] for line in lines for i in range(8 - n)]


def fold(group):
    return int(uid("verse", "fold", group)[:8], 16) % 5


def lexicon(pairs):
    """One historical continuation has the same reference weight as all models for that opening."""
    hist, synthetic = Counter(), Counter()
    repeats = None
    for verses in pairs:
        if repeats is None:
            repeats = len(verses) - 1
        if not 1 <= repeats == len(verses) - 1:
            raise ValueError("Each training example needs all specified continuations")
        for j, lines in enumerate(verses):
            check(lines)
            if lines[0] != verses[0][0]:
                raise ValueError("Different opening in pair")
            for n in (1, 2, 3):
                (synthetic if j else hist).update(grams(lines[1:], n))
    if not hist or sum(hist.values()) * repeats != sum(synthetic.values()):
        raise ValueError("Unbalanced n-gram counts")
    return dict(
        repeats=repeats, counts={s: [hist[s], synthetic[s]] for s in sorted(set(hist) | set(synthetic))}
    )


@lru_cache(maxsize=16384)
def statistics(r, h, m):
    model = m / r
    return math.log((model + 0.5) / (h + 0.5)), int(h + m == 0), math.log1p(h + model)


def inputs(lines, lex, lookup):
    from .verse_study import rhyme

    check(lines)
    first, tail = lines[0], lines[1:]
    units = grams(tail, 1)
    bi = grams(tail, 2)
    x = []
    for tokens in [units, bi, grams(tail, 3)]:
        values = [statistics(lex["repeats"], *lex["counts"].get(g, (0, 0))) for g in tokens]
        for column in zip(*values, strict=True):
            x.append(math.fsum(column) / len(column))
    same_column = sum(4 - len(set(col)) for col in zip(*lines, strict=True))
    adjacent = sum(a == b for s in tail for a, b in zip(s, s[1:]))
    repeated = sum(7 - len(set(s)) for s in tail)
    names = lookup.get(first[-1], [])
    target = names[0] if len(names) == 1 else None
    rh = rhyme(tail[0], tail[-1], target, lookup)
    ends = [len(lookup.get(s[-1], [])) for s in [tail[0], tail[-1]]]
    toggle = sum((u[k] in lookup) != (v[k] in lookup) for u, v in zip(lines, tail) for k in (1, 3, 5))
    x += [
        len(units) - len(set(units)),
        len(bi) - len(set(bi)),
        sum(c in first for c in units),
        same_column,
        adjacent,
        repeated,
        int(rh["passed"]),
        int(rh["same"]),
        ends.count(0),
        sum(k > 1 for k in ends),
        sum(c in lookup for c in units),
        int(tail[1][-1] in lookup),
        toggle,
    ]
    if len(x) != len(LABELS) or not all(math.isfinite(v) for v in x):
        raise ValueError("Invalid verse measurements")
    return x


def prob(z):
    v = math.exp(-abs(z))
    return 1 / (1 + v) if z >= 0 else v / (1 + v)


def decide(raw, p, ref):
    upper, lower = ref["human"], ref["model"]
    n = len(upper)
    if n < 1 or len(lower) != n:
        raise ValueError("Unbalanced calibration groups")
    h = (1 + sum(t >= raw for t in upper)) / (n + 1)
    m = (1 + sum(t <= raw for t in lower)) / (n + 1)
    label = "uncertain"
    if ref["usable"]:
        if p >= 0.8 and h <= 0.05:
            label = "model"
        elif p <= 0.2 and m <= 0.05:
            label = "human"
    return dict(direction=label, human_tail=h, model_tail=m)


def predict(recipe, lines, lookup):
    x = inputs(lines, recipe["lexicon"], lookup)
    f = recipe["fit"]
    terms = [(v - m) * w for v, m, w in zip(x, f["center"], f["weight"], strict=True)]
    z = math.fsum([f["offset"], *terms])
    cal = recipe["calibration"]
    p = prob(z * cal["slope"] + cal["offset"])
    return dict(x=x, terms=terms, raw=z, probability=p, **decide(z, p, recipe["tails"]))


def fit_reader(text):
    raw = [s for s in a.BREAK.split(text) if s]
    check(raw)
    lines = [a.simple(s) for s in raw]
    from .common import read
    from .verse_study import OUT

    known = next((r for r in read(a.HISTORY) if r["lines"][0] == lines[0]), None)
    exact = known is not None and known["lines"] == lines
    if exact:
        print(f"与 2021 年档案所载{known['author']}《{known['title']}》文字相同。")
    if known and known["split"] != "test":
        print("起句见于训练、开发或校准，暂不估计来源。")
        return
    recipe = load_json(OUT / "reader.json")["deploy"]
    lookup = a.letters(load_json(a.TABLE))
    x = predict(recipe, lines, lookup)
    print("七言续写参考 · 每句七字，给定第一句，先验各半")
    print(" / ".join(lines))
    names = {"model": "疑似模型续写", "human": "更像历史续句", "uncertain": "证据不足"}
    if exact and x["direction"] == "model":
        print("这是历史稿误报。以下统计估计不能推翻档案记录。")
    p = x["probability"]
    estimate = "低于 0.01%" if p < 0.0001 else "高于 99.99%" if p > 0.9999 else f"{p:.2%}"
    print(names[x["direction"]], "本次对照下的条件估计", estimate)
    for label, sign in [("偏模型", 1), ("偏历史", -1)]:
        best = sorted((sign * v, j) for j, v in enumerate(x["terms"]) if sign * v > 0)
        if not best:
            print(label, "没有同向项")
        else:
            for _, j in best[-2:][::-1]:
                print(label, LABELS[j], f"值 {x['x'][j]:.4g}，对校准前分差贡献 {x['terms'][j]:+.3f}")
    print("仅作同任务统计对照。即使是同一首古诗，模型也可能逐字复现。")
