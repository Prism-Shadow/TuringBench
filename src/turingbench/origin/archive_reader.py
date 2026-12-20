"""Resources used by the historical reader. It never borrows the original calibration."""

from __future__ import annotations

from functools import lru_cache

from . import archive_set as arc
from .catalog import load_json, schema, sha256


def reference(d):
    if d not in arc.DOMAINS:
        raise ValueError("历史版仅用于十二个文字领域")
    info = load_json(arc.SELECTION)["domains"][d]
    s = schema(d)
    params = load_json(arc.MODEL / "reference" / (d + ".json"))
    if params["domain"] != d or params["reference"]["pairs"] != info["counts"]["train"]:
        raise ValueError("历史版参照样本有误")
    s.update(
        counts=info["counts"],
        groups=info["groups"],
        sha256=params["sha256"],
    )
    return s, params["reference"], dict(languages=info["languages"]["train"])


def calibration(d):
    if d not in arc.DOMAINS:
        raise ValueError("Expected a supported domain")
    return arc.MODEL / "calibration" / (d + ".json")


def dependencies(d):
    return dict(
        selection=sha256(arc.SELECTION),
        reference=sha256(arc.MODEL / "reference" / (d + ".json")),
        adapter=sha256(arc.ADAPTER / "adapter_model.safetensors"),
        domain=d,
    )


@lru_cache(maxsize=1)
def scores():
    return load_json(arc.SUMMARY)


@lru_cache(maxsize=12)
def resources(d):
    s, ref, settings = reference(d)
    cfg = load_json(calibration(d))
    results = scores()
    if cfg["deps"] != dependencies(d) or cfg["deps"] != results["domains"][d]["deps"]:
        raise ValueError("历史版校准与模型不匹配")
    test = results["domains"][d]["test"]["archive"]
    if test["real"] != s["counts"]["test"] or test["groups"] != s["groups"]["test"]:
        raise ValueError("历史版测试分组不一致")
    return s, ref, settings, cfg["direct"], test


def language_note(d, language):
    """Report source language as context only. A detected script can be different."""
    meta = scores()["domains"][d]
    value = meta["by_language"].get(language)
    if not value:
        return "没有对应语言的历史测试样本，分数不适用于跨语言推断。"
    m = value["archive"]
    label = {"zh": "中文", "en": "英文"}.get(language, language)
    count = m["counts"]["human"]
    return (
        f"历史版同领域标为{label}的测试有 {m['real']:,} 对、{m['groups']:,} 组，"
        f"其中人类稿误报 {count['model']} 份，证据不足 {count['uncertain']} 份。"
        "测试按原任务语言分列，本次仅按输入字符近似匹配。"
    )
