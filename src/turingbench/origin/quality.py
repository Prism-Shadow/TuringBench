"""Outcome, proxy and style measurements. Independent of the single-item detector."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal

from .common import rng
from .writing import EN_SOCIAL, RULES, TOKEN, content

# Pairs with a missing measurement on either side are omitted for that endpoint only.
MEASURES = {
    "browser-exploration": ("arrival", "drift", "revisit", "efficiency"),
    "desktop-workflow": ("lag2", "dominant_loop", "new_late"),
    "game-cooperation": ("repeat_block", "blocked_near", "dual_wait", "same_action"),
    "game-exploration": ("search_repeat", "search_stay", "search_step", "search_edge"),
    "error-recovery": ("unfixed", "repaired_fast", "wrong_after", "delete_run"),
    "interaction-pace": ("step_fast", "step_auto", "step_long", "step_cv"),
    "proactive-speaking": ("speak_rate", "topic_speak", "offtopic_speak", "other_speak"),
    "restraint": ("close_speak", "other_speak", "speak_rate", "silent_streak"),
    "storyboard": ("sketch_cut", "center_jump", "return_rate", "side_flip"),
    "finished-video": ("loud_jump", "audio_step", "tail_head", "speed_jump", "duration_flip"),
    "poster": ("weak_ink", "overprint", "clipped_ink"),
    "slide-aesthetics": ("weak_ink", "overprint", "clipped_ink"),
    "data-viz": ("nominal_path", "axis_ellipsis", "nonzero_requested"),
    "web-ui": ("mobile_scroll", "small_type", "outside", "mobile_outside", "hidden"),
    "speech": ("energy_jump", "silent", "periodic_sd", "flux"),
    "photo-32": ("seam8", "freq_hi", "corr_rgb", "pixel_step"),
    "photo": ("seam8", "freq_hi", "corr_rgb", "pixel_step"),
    "python": ("failed", "syntax_ok", "n_guard", "n_branch"),
    "localization": ("anchor_loss", "anchor_new", "missing_year", "missing_percent"),
    "copywriting": ("coverage", "unstated_fabric", "fabric_missing", "generic"),
    "architecture": ("condition", "opposition", "specific", "number_phrases", "limits"),
    "technical-blog": ("specific", "condition", "tech_terms", "number_phrases", "limits"),
    "fiction": ("sense", "affect", "third", "quote", "time_words"),
    "personal-essay": ("conclusion", "first", "sense", "time_words", "generic"),
    "banter": ("humor", "reason", "explain_joke", "filler"),
    "empathy": ("advice_first", "advice", "apology", "query"),
    "context-recall": ("older_overlap", "query", "number_phrases"),
    "disagreement": ("refusal", "apology", "opposition", "hedge"),
    "abstract": ("specific", "number_phrases", "generic", "hedge"),
    "open-qa": ("generic", "specific", "first", "hedge"),
}
SPECIAL = {
    "weak_ink": "与原背景亮度差过低的字迹占比",
    "clipped_ink": "出界字迹比例",
    "overprint": "叠印字迹比例",
    "nominal_path": "用线或面积连接名义横轴的比例",
    "axis_ellipsis": "带省略号的图中文字比例",
    "nonzero_requested": "柱图或面积图显式要求定量轴不从零开始的比例",
    "mobile_scroll": "手机视口额外横向宽度占比",
    "small_type": "桌面端字号小于 12 CSS 像素的段落比例",
    "outside": "桌面端无面积或完全在视口横向范围外的段落比例",
    "mobile_outside": "窄屏无面积或完全在视口横向范围外的段落比例",
    "hidden": "桌面端明确隐藏的段落比例",
    "failed": "未通过沙箱测试的比例（含资源与兼容性失败）",
    "anchor_loss": "英文年份或百分数未在译文中逐值匹配的比例",
    "anchor_new": "译文出现额外年份或百分数的样本比例",
    "missing_year": "年份未逐值匹配比例（限有年份的原文）",
    "missing_percent": "百分数未逐值匹配比例（限有百分数的原文）",
    "coverage": "文案逐字覆盖输入属性的比例",
    "unstated_fabric": "提到输入未明列的面料的样本比例",
    "fabric_missing": "未逐字提及任一给定材质的样本比例（限指定材质）",
    "limits": "含限制、风险或代价词的比例",
    "advice_first": "在明确安慰或情感确认前给出建议的比例",
    "explain_joke": "明示解释笑点或玩笑的比例",
    "echo": "复用前一轮至少连续四个单元的比例",
    "older_overlap": "含仅在更早轮出现的内容词的比例",
    "reuse": "另组训练材料中出现过的连续词组或字串比例",
    "recurrence": "自身重复的连续词组或字串比例",
    "answer_sim": "同域异组回答的平均语义相似度",
    "affinity": "与当前输入的语义相似度",
    "specificity": "与当前输入相似度减去异组输入均值",
    "retrieval": "语义检索在固定数量的候选中找回输入的比例",
}

YEAR = re.compile(r"(?<![\d.,])(?:1[6-9]|20)\d{2}(?!\d)")
PERCENT = re.compile(r"(?<![\d.,])(\d+(?:\.\d+)?)\s*(?:%|per\s*cent\b)|百分之\s*(\d+(?:\.\d+)?)", re.I)
FABRICS = (
    "丝绸",
    "真丝",
    "丝绒",
    "雪纺",
    "亚麻",
    "棉麻",
    "纯棉",
    "全棉",
    "涤纶",
    "聚酯纤维",
    "羊毛",
    "羊绒",
    "毛呢",
    "针织",
    "牛仔",
    "皮革",
    "蕾丝",
    "蚕丝",
    "天丝",
    "氨纶",
    "锦纶",
    "尼龙",
    "灯芯绒",
    "羽绒",
    "棉质",
)
LIMIT = re.compile(
    r"\b(?:costs?|risks?|overhead|constraints?|limitations?|trade-?offs?|drawbacks?|fail(?:s|ed|ures?)?|incompatible|timeout)\b|代价|权衡|限制|缺点|成本|开销|风险|失败|瓶颈|约束|不兼容|超时",
    re.I,
)
JOKE = re.compile(
    r"\b(?:just kidding|just joking|that was a joke|the joke is|funny because|pun intended)\b|开个玩笑|只是开玩笑|笑点在|之所以好笑|这是个?笑话|这是个?梗",
    re.I,
)
ACK = re.compile(
    r"\b(?:i'm sorry|i am sorry|i understand|sounds? (?:like|hard|tough)|must (?:be|have)|i know how|i feel for|i can imagine|that's (?:hard|terrible|awful|tough))\b|辛苦了|心疼|抱抱|我懂|听起来|理解你|能体会|一定很|确实很|真不容易|能理解|替你",
    re.I,
)


def anchors(s):
    value = unicodedata.normalize("NFKC", s)
    return ({int(t) for t in YEAR.findall(value)}, {Decimal(a or b) for a, b in PERCENT.findall(value)})


def loss(expected, actual):
    return 1 - len(expected & actual) / len(expected) if expected else None


def ngrams(s, k):
    units = TOKEN.findall(s.casefold())
    return [tuple(units[i : i + k]) for i in range(len(units) - k + 1)]


def gram_ids(text, k):
    # Avoid Python's randomized hash for persisted calculations.
    return [hashlib.blake2b("\0".join(g).encode(), digest_size=8).digest() for g in ngrams(text, k)]


def bank(rows):
    """Balance the number of reference windows per training pair before building lexicons."""
    tables = defaultdict(set)
    for r in rows:
        if r["split"] != "train":
            continue
        k = 6 if r["lang"] == "zh" else 4
        seqs = [gram_ids(r[s], k) for s in ("human", "ai")]
        size = min(map(len, seqs))
        for i, seq in enumerate(seqs):
            ref = tables[(r["domain"], r["lang"], i)]
            ref.update(rng("phrases", r["case"], i).sample(seq, size))
    return tables


def text_checks(r, text, side, tables):
    d, ctx = r["domain"], r["context"]
    out = {}
    lang = r["lang"]
    windows = gram_ids(text, 6 if lang == "zh" else 4)
    ref = tables.get((d, lang, side))
    if windows and ref:
        out["reuse"] = sum(w in ref for w in windows) / len(windows)
        out["recurrence"] = 1 - len(set(windows)) / len(windows)
    if d in EN_SOCIAL:
        lines = [re.sub(r"^[A-Z]\s*[:：]\s*", "", s) for s in ctx.splitlines()]
        out["echo"] = bool(set(ngrams(lines[-1], 4)) & set(ngrams(text, 4)))
        if len(lines) > 1:
            out["older_overlap"] = bool((content(" ".join(lines[:-1])) - content(lines[-1])) & content(text))
    if d == "localization":
        y, p = anchors(ctx)
        y1, p1 = anchors(text)
        out.update(
            missing_year=loss(y, y1),
            missing_percent=loss(p, p1),
            anchor_loss=(len(y - y1) + len(p - p1)) / (len(y) + len(p)) if y or p else None,
            anchor_new=bool((y1 - y) or (p1 - p)),
        )
    elif d == "copywriting":
        items = [v.split("#", 1) for v in ctx.split("*") if "#" in v]
        values = {v for _, v in items if v}
        fabric = {v for t, v in items if t == "材质" and v}
        out.update(
            coverage=sum(v in text for v in values) / len(values) if values else None,
            unstated_fabric=any(v in text and v not in ctx for v in FABRICS),
            fabric_missing=not any(v in text for v in fabric) if fabric else None,
        )
    elif d == "empathy":
        advice, ack = RULES["advice"].search(text), ACK.search(text)
        out["advice_first"] = bool(advice and (not ack or advice.start() < ack.start()))
    elif d == "banter":
        out["explain_joke"] = bool(JOKE.search(text))
    elif d in {"technical-blog", "architecture"}:
        out["limits"] = bool(LIMIT.search(text))
    return out


def check_pair(r, vectors, tables=None, semantic=None, other="ai"):
    """All functions below are downstream of feature extraction and never passed to the fit."""
    d = r["domain"]
    both = []
    for i, key in enumerate(("human", other)):
        values = vectors[i]
        out = {k: values[k] for k in MEASURES[d] if k in values}
        if d == "finished-video" and not values["audio_present"]:
            for k in ("loud_jump", "audio_step"):
                out.pop(k, None)
        if "quality" in r:
            out.update({k: v for k, v in r["quality"][key].items() if k in MEASURES[d]})
        if "status" in r:
            out["failed"] = int(r["status"][key] != "pass")
        if tables is not None:
            measures = text_checks(r, r[key], i, tables)
            out.update(
                {
                    k: v
                    for k, v in measures.items()
                    if k in MEASURES[d] or k in {"reuse", "echo", "recurrence"}
                }
            )
        if semantic and key in semantic:
            out.update(semantic[key])
        both.append(out)
    return {
        k: [round(float(a[k]), 7) for a in both]
        for k in sorted(set(both[0]) & set(both[1]))
        if both[0][k] is not None and both[1][k] is not None
    }
