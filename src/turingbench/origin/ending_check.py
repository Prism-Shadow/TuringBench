"""One independent terminal-period sensitivity check, keeping the actual reading unchanged."""

from __future__ import annotations

import math
import re
from functools import lru_cache

from . import segments, writing
from .catalog import RESULTS, load_json
from .decision import LABELS_ZH, decide
from .evidence import calibrated

LAST = re.compile(r"[A-Za-z0-9\u3400-\u9fff]$")
NOTE = "固定原领域与先验，只增减一个句号，重新分段、试删与校准。断句可能改变语气或含义。两次结果都不能用来确认作者身份。"


def alternative(text, lang):
    """Only change a single period adjoining a lexical unit. Never discard other punctuation."""
    original = text.rstrip()
    trailing = text[len(original) :]
    if lang not in ("en", "zh") or not original:
        return None
    if original[-1] in ".。":
        if not LAST.search(original[:-1]):
            return None
        return "remove", original[-1], original[:-1] + trailing
    if LAST.search(original):
        mark = "。" if lang == "zh" else "."
        modified = original + mark + trailing
        if len(modified) <= 40000 and len(writing.clean(modified)) <= 20000:
            return "add", mark, modified
    return None


def decompose(m0, m1, curve0, curve1, prior=0.5):
    a = calibrated(m0, curve0, prior)
    b = calibrated(m1, curve0, prior)
    c = calibrated(m0, curve1, prior)
    d = calibrated(m1, curve1, prior)
    reader = ((b - a) + (d - c)) / 2
    calibration = ((c - a) + (d - b)) / 2
    if not math.isclose(reader + calibration, d - a, abs_tol=1e-12):
        raise ArithmeticError("Components do not sum to total")
    return a, d, reader, calibration


@lru_cache(maxsize=1)
def research():
    return load_json(RESULTS / "ending" / "summary.json")["by_domain"]


def context(domain):
    table = research()[domain]
    return dict(
        pairs=table["pairs"],
        groups=table["groups"],
        **{
            s: {key: table[s]["values"][key] for key in ("changed", "absolute", "opposite")}
            for s in ("human", "ai")
        },
    )


def describe(report, change, second, prob, reader, curve, clipped, identical):
    action, mark, _ = change
    first = report["decision"]
    delta = prob - report["probability"]
    if not math.isclose(reader + curve, delta, abs_tol=1e-10):
        raise ValueError("Different base prediction")
    opposite = {first, second} == {"human", "model"}
    if opposite:
        message = "只改句尾后，两次明确判断相反。先保留意见并查阅完整原稿。"
    elif first != second:
        message = "只改句尾后，一次有明确方向，另一次证据不足。请核对原始语境。"
    elif abs(delta) >= 0.1:
        message = "只改句尾后，估计变化至少 10 个百分点。请核对原始语境。"
    else:
        message = "这次只改句尾没有改变判断方向。其他编辑和材料仍可能不同。"
    if identical:
        message += " 两次读取的片段相同，句尾在模型读取范围之外。"
    if clipped and not identical:
        message += " 至少一版超过了原文模型的读取长度。"
    return dict(
        action=action,
        mark=mark,
        original=report["probability"],
        counterfactual=prob,
        delta=delta,
        reader=reader,
        calibration=curve,
        decision=second,
        conclusion=LABELS_ZH[second],
        changed=first != second,
        opposite=opposite,
        alert=first != second or abs(delta) >= 0.1,
        identical_input=identical,
        clipped=clipped,
        message=message,
        note=NOTE,
        reference=context(report["domain"]),
    )


def inspect(detector, report, observation, problem, records, curve0, settings):
    from . import short_text
    from .catalog import vector
    from .classify import artifacts, input_flags, observed_language
    from .decoder import predict

    domain, _, options, text = observation
    change = alternative(text, observed_language(text))
    if not change:
        return None
    modified = change[-1]
    desc = short_text.describe(modified)
    if desc[0] != report["observed_units"]:
        return None
    curve1 = short_text.mapping(settings, desc)
    variant = segments.segment(modified, detector.codec.tok.backend_tokenizer)
    same = variant == problem
    if same:
        other = records
    else:
        n = len(variant["parts"])
        tasks = [variant] + ([segments.drop(variant, j) for j in range(n)] if n > 1 else [])
        other = predict(detector.model, detector.codec, domain, tasks, detector.device, 8)
    m0 = records[0]["margin"]
    m1 = other[0]["margin"]
    balanced = calibrated(m1, curve1)
    _, p1, reader, curve = decompose(m0, m1, curve0, curve1, report["prior"])
    schema, ref, cfg, _ = artifacts(domain)
    x = vector(schema["columns"], writing.features(modified))
    audit = segments.checks(other[0]["codes"], m1, [r["margin"] for r in other[1:]])
    flags = input_flags(
        x, schema, ref, cfg, options[0]["probability"] if options else None, observed_language(modified)
    )
    flags.extend(segments.support_flags(audit, balanced))
    decision, _ = decide(curve1, balanced, p1, flags)
    return describe(
        report, change, decision, p1, reader, curve, problem["clipped"] or variant["clipped"], same
    )


def lines(r):
    if not (check := r.get("ending_check")):
        return []
    op = "补上" if check["action"] == "add" else "去掉"
    ref = check["reference"]
    return [
        "句尾敏感性　" + check["message"],
        f"原稿 {check['original']:.2%}。{op}句末的「{check['mark']}」后 {check['counterfactual']:.2%}，"
        f"{check['conclusion']}。改动后减原稿为 {check['delta'] * 100:+.2f} 个百分点。",
        f"在两种切换顺序之间取平均，原文读数贡献 {check['reader'] * 100:+.2f} 个百分点，"
        f"校准贡献 {check['calibration'] * 100:+.2f} 个百分点。",
        f"另测同领域 {ref['pairs']:,} 对至多 48 个字词单元的片段。历史侧 {ref['human']['changed']:.2%}、"
        f"生成侧 {ref['ai']['changed']:.2%} 改变了判定，包括转入或离开证据不足。",
        NOTE,
    ]
