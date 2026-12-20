"""Numerical evidence checks and abstention policy shared by the study, CLI and local reader."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from functools import lru_cache

from . import counts as c
from .catalog import load_json, sha256
from .evidence import calibrated

ENGINES = ("chinese", "simple")
ALPHA = 0.05
DECISIVE = 0.8
ABSTAIN = "uncertain"
REASONS = {
    "small": "可用的校准材料少于每类 30 件",
    "groups": "独立校准组不足 5 组",
    "weak": "在该领域的开发对照中不能稳定区分来源",
    "flat": "校准后无法区分方向",
    "probability": "疑似概率处于中间区间",
    "tail": "相反来源中有较多同样极端的分数",
    "evidence": "找不到同向、可复核的主要线索",
    "effect": "去掉同向主要线索后，分差变化方向或幅度未达标准",
    "language": "暂缺这种语言的对应参照",
    "short": "可分析的正文过短",
    "route": "自动选择领域缺乏把握",
    "outlier": "多个指标超出训练取值范围",
}


def gates(cal):
    flags = []
    if cal["n"] < 30:
        flags.append("small")
    if cal["groups"] < 5:
        flags.append("groups")
    if cal["dev_auc"] is None or cal["dev_auc"] < 0.6:
        flags.append("weak")
    if cal["slope"] <= 0:
        flags.append("flat")
    return flags


def tails(cal, score):
    """Include scores tied with the new item in both tails. Denominators are item counts, not groups."""
    h = cal["human"]
    m = cal["model"]
    return dict(
        model=(len(h) - bisect_left(h, score) + 1) / (len(h) + 1),
        human=(bisect_right(m, score) + 1) / (len(m) + 1),
    )


def observed(cells, scores):
    """Do not reselect a substitute from columns outside the observed table."""
    selected = c.leaders(cells)
    if set(scores) != {"full", *selected}:
        raise ValueError("Expected exactly one ablation per displayed direction")
    raw = scores["full"]["margin"]
    simple = c.simple(cells)
    return dict(
        chinese=dict(raw=raw, delta={k: raw - scores[k] for k in selected}),
        simple=dict(
            raw=simple, delta={k: simple - c.simple(cells[:i] + cells[i + 1 :]) for k, i in selected.items()}
        ),
    )


def confirm(delta):
    if set(delta) - set(c.DIRECTIONS) or not all(math.isfinite(v) for v in delta.values()):
        raise ValueError("Invalid ablation")
    return {k: (1 if k == "model" else -1) * v >= c.MIN_CHANGE for k, v in delta.items()}


def decide(observation, cal, prior=0.5, flags=()):
    score = observation["raw"]
    p = calibrated(score, cal, prior)
    balanced = calibrated(score, cal)
    tail = tails(cal, score)
    checked = confirm(observation["delta"])
    bad = gates(cal) + list(flags)
    direction = "model" if p >= DECISIVE else "human" if p <= 0.2 else ABSTAIN
    if direction == ABSTAIN:
        bad.append("probability")
    else:
        if tail[direction] > ALPHA:
            bad.append("tail")
        if direction not in checked:
            bad.append("evidence")
        elif not checked[direction]:
            bad.append("effect")
    return dict(
        p=p,
        balanced=balanced,
        tail=tail,
        checked=checked,
        reasons=bad,
        direction=direction if not bad else ABSTAIN,
    )


def statement(d, ref, cells, observation):
    """Expose the exact bounds for each interval. Values shown at five significant figures are rounded."""
    terms = {t["column"]: t for t in ref["terms"]}
    labels = c.definition(d)["description"]
    summary = {}
    leaders = c.leaders(cells)
    ok = confirm(observation["delta"])
    if set(leaders) != set(ok):
        raise ValueError("Missing measured change")
    for name, i in leaders.items():
        j, v, a, h, rank = cells[i]
        key = ref["columns"][j]
        t = terms[j]
        b = bisect_right(t["cuts"], v)
        m0, h0, groups = t["cells"][b]
        if (a, h) != (m0, h0) or groups < c.MIN_GROUPS or rank != c.rank(a, h) or a + h < c.QUALIFY or a == h:
            raise ValueError("Unverifiable statement")
        summary[name] = dict(
            label=labels[key],
            key=key,
            slot=c.LETTERS[i],
            value=v,
            rounded=c.measured(v),
            model=a,
            human=h,
            groups=groups,
            priority=rank,
            lower=t["cuts"][b - 1] if b else None,
            upper=t["cuts"][b] if b < len(t["cuts"]) else None,
            span=t["span"],
            within=t["span"][0] <= v <= t["span"][1],
            change=observation["delta"][name],
            confirmed=ok[name],
        )
    return summary


@lru_cache(maxsize=36)
def resources(d):
    from .counts_infer import dependency

    ref = c.reference(d)
    path = c.path(d, "calibration")
    bundle = load_json(path)
    info = load_json(c.SUMMARY)["domains"][d]
    if (
        bundle["dependencies"] != dependency(d)
        or info["predictions"] != bundle["predictions"]
        or info["predictions"] != sha256(c.path(d, "raw"))
        or info["test"]["pairs"] != load_json(c.INVENTORY)["datasets"][d]["counts"]["test"]
    ):
        raise ValueError("校准包与实测材料不一致")
    return ref, bundle, info
