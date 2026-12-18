"""Build a readable, excerpt-free note from an existing prediction. No further inference."""

from __future__ import annotations

from . import ending_check, group_alerts, script_note, transfer_note, typicality
from .bands import describe

NAMES = {
    "lora": "跨域微调",
    "review": "联合复核",
    "direct": "原文微调",
    "archive": "历史版原文微调",
    "reference": "统计对照",
    "passages": "逐段复算",
}


def percent(value):
    if value is None:
        return "未估计"
    if 0 < value < 0.001:
        return "低于 0.1%"
    if 0.999 < value < 1:
        return "高于 99.9%"
    return f"{value:.1%}"


def measurement(entry):
    """Include the arithmetic and caveats but omit all local snippets and grids."""
    item = entry.get("image_measure") or entry.get("trace") or entry.get("computation")
    if not item:
        return ""
    return " " + item["calculation"] + item.get("details", "") + item["qualification"]


def visual(r):
    if v := r.get("visual"):
        return [v["description"], v["note"]]
    return []


def line(entry, engine, sign):
    """For the table reader, discard weak or contradictory ablations."""
    if "neutral" in entry:
        return abs(
            entry["effect"]
        ), f"第 {entry['index']} 段的贡献归零后，估计为 {percent(entry['neutral'])}。"
    if "fragment" in entry:
        return abs(entry["effect"]), f"试删片段 {entry['fragment']} 后，估计为 {percent(entry['without'])}。"
    label = f"{entry['measurement']}为 {entry['value']:.4g}"
    if engine == "reference":
        return abs(
            entry["effect"]
        ), f"{label}，该档对原始分差的贡献为 {entry['effect']:+.3f}。" + measurement(entry)
    test = entry.get("ablation")
    if not test or test["status"] != "consistent" or sign * test["effect"] <= 0:
        return None
    return abs(test["effect"]), f"{label}，移除此项后估计为 {percent(test['without'])}。" + measurement(entry)


def highlights(r):
    rows = []
    for label, side, sign in (("偏模型", "for_model", 1), ("偏人类", "against_model", -1)):
        options = [line(e, r["engine"], sign) for e in r["evidence"][side]]
        best = max((item for item in options if item and item[0] > 0), key=lambda item: item[0], default=None)
        if best:
            rows.append(label + "　" + best[1])
    if study := r.get("word_check"):
        from .word_checks import LABELS

        for test in study["tests"]:
            if not test.get("highlight", test["passed"]):
                continue
            name = LABELS[test["category"]]
            side = "偏模型" if test["direction"] == "model" else "偏人类"
            rows.append(
                f"词句核对 · {side}　片段 {test['fragment']} 的一处{name}通过对照。"
                f"试删该处后为 {percent(test['without'])}，另删同段等长对照后为 {percent(test['placebo'])}。"
            )
    if photo := r.get("photo_review"):
        rows.append("视觉复核　" + photo["conclusion"] + "。上方估计来自跨域模型，最终方向要求两项一致。")
    if not rows:
        rows.append("当前输入没有可单独列出的稳定线索。")
    return rows


def placement(r):
    item = r.get("placement")
    if not item:
        return []
    if item.get("reason"):
        return ["独立的版面检查　" + item["reason"]]
    out = [
        "三块文字的位置 · " + item["warning"],
        f"重排任务的条件估计为 {percent(item['probability'])}。校准参照有 {item['reference_authors']} 组，"
        f"加一后的历史组高分尾部比例为 {percent(item['tail'])}。",
    ]
    for sign in (1, -1):
        v = max(item["features"], key=lambda x: sign * x["contribution"])
        if sign * v["contribution"] > 0:
            out.append(
                f"{v['label']}对应的对数几率贡献 {v['contribution']:+.3f}，单独改为训练均值后为 {percent(v['neutral'])}。"
            )
    return [*out, item["note"]]


def build(r):
    """Select only defined numeric, category and fixed message fields. Never interpolate excerpts."""
    lines = highlights(r)
    method = "测试预测重放" if r.get("replayed") else "本机分析"
    routing = "自动建议领域" if r["candidates"] else "指定领域"
    parts = [
        "TuringBench · Origin24　来源分析摘要",
        f"{method}　{routing}　{r['domain_zh']}　{NAMES[r['engine']]}",
        "",
        r["conclusion"],
        f"模型来源条件估计 {percent(r['probability'])}，设定模型先验 {percent(r['prior'])}。",
        f"两类各半时的估计为 {percent(r['balanced_probability'])}。",
    ]
    if r["flags"]:
        parts.append("判定限制　" + "、".join(r["flags"]) + "。")
    parts.extend(ending_check.lines(r))
    parts.extend(typicality.lines(r))
    if limits := r.get("selection_risk"):
        from .selection_bounds import lines as selection_lines

        parts.extend(selection_lines(limits))
    if extra := r.get("transfer"):
        parts.extend(["", "更换生成器后的表现", *transfer_note.lines(extra)])
    parts.extend(["", "主要线索", *visual(r), *lines, r["evidence_note"]])
    if extra_lines := placement(r):
        parts.extend(["", *extra_lines])
    if item := r.get("format_check"):
        parts.extend(
            [
                "",
                "遮掉具体文字后的独立对照",
                f"同样先验下只看格式的条件估计为 {percent(item['probability'])}。"
                f"指定领域的 {item['n']:,} 道历史测试题上，格式对照 AUC 为 {item['auc']:.3f}。",
                item["note"] + item["warning"],
            ]
        )
    if study := r.get("word_check"):
        from .word_checks import LABELS, NOTE

        parts.extend(["", "词句与同段对照", f"重读原稿为 {percent(study['base'])}。"])
        for test in study["tests"]:
            subject = test["cohort"]
            label = LABELS[test["category"]]
            parts.append(
                f"片段 {test['fragment']} · {label}　{test['status']}。"
                f"相近训练对照中含有此类措辞的有模型 {subject['model']}/{subject['pairs']}、"
                f"人类 {subject['human']}/{subject['pairs']}。"
            )
        parts.append(NOTE)
    if surface := r.get("surface_reference"):
        reference = []
        if group := r.get("peers"):
            reference.append(group["summary"])
            if group["warning"]:
                reference.append(group["warning"])
        for d in ("for_model", "against_model"):
            if not surface[d]:
                continue
            e = surface[d][0]
            effect = "提高" if e["effect"] > 0 else "降低"
            reference.append(
                f"{e['measurement']}为 {e['value']:.4g}，在统计对照中{effect}得分。全域训练材料同档占比为"
                f"模型 {percent(e['model_frequency'])}、人类 {percent(e['human_frequency'])}。"
                + measurement(e)
            )
            if more := e.get("peers"):
                reference.append(more["note"])
        if reference:
            parts.extend(["", "同领域语料参照", *reference, r["surface_note"]])
    if ledger := r.get("ledger"):
        parts.append(
            f"读入 {ledger['retained']} / {ledger['units']} 个字词，"
            f"含先验截距 {ledger['intercept']:+.3f}，合计对数几率 {ledger['log_odds']:+.3f}。"
        )
    m = r["test"]
    parts.extend(
        [
            "",
            "留出测试与适用范围",
            f"已知领域的对照有 {m['real']} 对、{m['groups']} 组。"
            f"排序 AUC 为 {m['auc']:.3f}，明确判定比例 {percent(m['coverage'])}。",
            f"人类材料被提示为模型生成的比例 {percent(m['issued_fpr'])}，"
            f"模型材料得到该提示的比例 {percent(m['issued_tpr'])}。",
            "以上为测试设置下的同领域统计，无法保证适用于本次输入。",
            *([r["group_risk"]["note"]] if r.get("group_risk") else []),
            *describe(r.get("score_band")),
            *script_note.lines(r.get("script_context")),
            *r["limits"],
            "",
            r["caution"],
        ]
    )
    return dict(highlights=lines, text="\n".join(parts))


def _prepare(r):
    if r["engine"] == "counts":
        from .counts_app import brief

        return dict(r, brief=brief(r))
    if r["engine"] == "agreement":
        from .joint_text import attach as together

        return together(r)
    extra = transfer_note.study(r["domain"], r["engine"])
    report = dict(r, transfer=extra) if extra else r
    if repeated := group_alerts.context(r["domain"], r["engine"]):
        report = dict(report, group_risk=repeated)
    if context := script_note.context(r):
        report = dict(report, script_context=context)
    return dict(report, brief=build(report))


def attach(r, *, standalone=True):
    """Keep follow-up questions separate from the numerical evidence, including nested reports."""
    if standalone and r["engine"] == "review" and not r.get("candidates"):
        from .selection_bounds import context

        if info := context(r["domain"], r["decision"], r["prior"]):
            r = dict(r, selection_risk=info)
    report = _prepare(r)
    if not standalone or r.get("candidates"):
        return report
    from .field_guide import NOTES

    if item := NOTES.get(r["domain"]):
        advice = item[2]
        note = report["brief"]["text"] + "\n\n人工复核建议 · 未参与评分\n" + advice
        return dict(report, brief=dict(report["brief"], text=note, review_step=advice))
    return report
