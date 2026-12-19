"""Shared refusal-to-classify policy. Evaluation uses the same gates as single-item inference."""

from __future__ import annotations

from functools import lru_cache

from .catalog import DATA, STUDIES
from .common import read


@lru_cache(maxsize=1)
def observed_scripts():
    """Only the observed script, never the true domain or the response source, for saved texts."""
    return {
        (r["case"], int(r["side"] == "ai")): r["script"]
        for r in read(DATA / "automatic-text.jsonl.gz")
        if r.get("script")
    }


def saved_script(d, case, side):
    if d not in STUDIES["text"] + STUDIES["qa"] + STUDIES["abstracts"]:
        return None
    return observed_scripts().get((case, side))


def test_flags(record, side, s, ref, languages):
    lang = saved_script(s["domain"], record["case"], side)
    flags = sample_flags(record["x"][side], s, ref)
    if lang and lang not in languages:
        flags.append("unknown_language")
    return flags


LABELS_ZH = {"model": "疑似模型生成", "human": "更接近历史人类样本", "uncertain": "证据不足"}
DISQUALIFIERS = {
    "dev_weak": "开发集上区分能力不足",
    "dev_groups": "独立开发分组不足",
    "cal_groups": "独立校准分组不足",
    "cal_small": "校准配对数过少",
    "flat": "校准后无法可靠排序",
    "short": "可观察文本单元过少",
    "outlier": "多项统计量超出训练取值范围",
    "unknown_language": "该语言不在此领域的训练样本中",
    "prior": "调整先验后未达到置信标准",
    "border": "未同时达到方向阈值与概率标准",
    "route": "自动领域判断不稳定",
    "no_fragment": "材料太短，无法复核片段",
    "no_effect": "删段测量未发现与结论方向一致的影响",
}


def gates(dev_auc, s, cal):
    blockers = []
    if dev_auc is None or dev_auc < 0.65:
        blockers.append("dev_weak")
    if s["groups"]["dev"] < 5:
        blockers.append("dev_groups")
    if s["groups"]["cal"] < 5:
        blockers.append("cal_groups")
    if s["counts"]["cal"] < 30:
        blockers.append("cal_small")
    if cal["slope"] <= 0:
        blockers.append("flat")
    return blockers


def sample_flags(x, s, ref):
    flags = []
    d = s["domain"]
    if d in STUDIES["text"] + STUDIES["qa"] + STUDIES["abstracts"]:
        if x[s["columns"].index("units")] < 5:
            flags.append("short")
    n = 0
    for term in ref["terms"]:
        v = x[term["index"]]
        a, b = term["span"]
        n += int(v < a or v > b)
    if n >= max(3, 0.25 * len(ref["terms"])):
        flags.append("outlier")
    return flags


def decide(cal, balanced, adjusted, flags):
    why = list(cal.get("blockers", [])) + list(flags)
    result = "uncertain"
    if not why:
        if balanced > cal["high"] and balanced >= 0.8:
            if adjusted >= 0.8:
                result = "model"
            else:
                why.append("prior")
        elif balanced < cal["low"] and balanced <= 0.2:
            if adjusted <= 0.2:
                result = "human"
            else:
                why.append("prior")
        else:
            why.append("border")
    return result, why
