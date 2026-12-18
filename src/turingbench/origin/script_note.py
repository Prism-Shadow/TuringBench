"""Show the whole observed-script denominator relevant to the selected route, after inference."""

from __future__ import annotations

from functools import lru_cache

from .catalog import RESULTS, load_json

SOURCE = RESULTS / "languages/by-script.json"
LABELS = {"zh": "中文组", "en": "英文组"}


@lru_cache(maxsize=1)
def reports():
    return load_json(SOURCE)


def describe(stats, script, auto):
    how = "自动选到" if auto else "手动指定"
    title = LABELS[script]
    if not stats:
        return dict(
            label=title,
            automatic=auto,
            rows={},
            summary=f"{how}此领域时，没有同属{title}的测试材料。",
            warning="无法单独评估这种输入的误报。",
        )
    h = stats["human"]
    m = stats["model"]
    count = h["decisions"].get("model", 0)
    positive = m["decisions"].get("model", 0)
    if h["n"]:
        first = f"人类 {h['n']:,} 份中误报 {count:,} 份"
    else:
        first = "没有同类人类对照"
    if m["n"]:
        second = f"模型 {m['n']:,} 份中检出 {positive:,} 份"
    else:
        second = "没有同类模型对照"
    desc = f"{how}此领域时，按文字粗分为{title}的主测试材料，{first}，{second}。"
    desc += f"两侧分别有 {h['groups']:,} 和 {m['groups']:,} 个来源组。"
    if auto:
        desc += f"其中 {h['wrong_domain'] + m['wrong_domain']:,} 份选错了领域，仍纳入统计。"
    warning = None
    if min(h["groups"], m["groups"]) < 20:
        warning = "至少一侧不足 20 个来源组，少数组的结果就能明显影响估计。"
    elif min(h["effective_groups"], m["effective_groups"]) < 10:
        warning = "多份材料集中于少数来源，条数可能夸大了可独立比较的范围。"
    elif count == 0:
        warning = "本组未见误报，仍不能保证其他材料也不会误报。"
    return dict(label=title, automatic=auto, rows=stats, summary=desc, warning=warning)


def context(r):
    b = r.get("score_band")
    if not b or b.get("reader") != r["engine"] or b.get("script") not in LABELS or not SOURCE.is_file():
        return None
    domain = reports().get(r["domain"], {})
    table = domain.get(r["engine"], {}).get(b["routing"])
    if table is None:
        return None
    return describe(table.get(b["script"]), b["script"], b["routing"] == "auto")


def lines(info):
    if not info:
        return []
    return [info["summary"]] + ([info["warning"]] if info["warning"] else [])
