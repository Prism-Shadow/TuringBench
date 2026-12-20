"""Single-document inference from a saved LoRA, reference and calibration. Offline by default."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from core import (
    BASE,
    hash_file,
    load,
    normalize,
    require,
    sha,
    size,
    uid,
)
from evidence import evidence, extract, language, report
from measurement import probability
from model import (
    ADAPTER,
    CALIBRATION,
    free_decode,
    open_adapter,
    predict,
    verify_decoding,
)
from supervision import REFERENCES, SYSTEM, TEXT_LABELS, chat, encode, target


def article(text, tok, refs):
    """Get a blind prompt from the article alone. No file locator, generator, period or labels."""
    text = normalize(text)
    lang = language(text)
    n = size(text, lang)
    require(n >= (120 if lang == "zh" else 90), "正文太短，至少需要 120 个汉字或 90 个英文单词。")
    require(n <= (4500 if lang == "zh" else 2600), "超出本轮实验长度，建议按完整章节分开送检。")
    require(
        not any(s in text for s in ("<|", "<think>", "</think>", "〈结束〉", "〈材料〉")),
        "含保留的模型控制标记。",
    )
    metrics, spans = extract(text, lang, True)
    ev = evidence(refs[lang], metrics)
    obs = ev["observations"]
    prefix = chat(tok, text, obs, True)
    require(len(encode(tok, prefix)) <= 7500, "正文超过推理长度范围。")
    return dict(
        id=uid("submitted", sha(text)),
        lang=lang,
        units=n,
        text_sha256=sha(text),
        prompt=prefix,
        supervised_analysis=target(obs),
        spans={e["key"]: spans[e["key"]] for e in obs},
        **ev,
    )


def exported_evidence(record, spans):
    return [dict(**cue, **spans[cue["key"]]) for cue in record["observations"]]


def reference_text(measure):
    examples = measure.get("examples", [])
    desc = f"{measure['metric']} {measure['value']:g}。"
    if examples:
        q = examples[0]
        desc += f"原文第 {q['start'] + 1} 至 {q['end']} 个字符「{q['quote']}」"
    elif measure.get("count") == 0:
        desc += "全篇未匹配。"
    else:
        desc += "按全文统计。"
    return desc


def warnings(record, check, p):
    warning = (
        "按同语种参考库和本次人工、模型各半的样本校准。训练题材仅含散文、小说、算法教程、工程博客和设计提案。"
        "跨题材复测中，英文问答漏判较多，论文摘要有误报。只供复核，不能据此认定作者使用了 AI。"
    )
    a, b, _ = record["observations"]
    contrary = all((v["percent"] - 50) * (p - 0.5) < 0 for v in (a, b))
    if contrary:
        warning = "前两项统计线索与模型分数的方向相反，建议查看原文。" + warning
    if record.get("units", 0) and not (
        (350 <= record["units"] <= 2350) if record["lang"] == "zh" else (200 <= record["units"] <= 1250)
    ):
        warning = "篇幅超出主要样本范围。" + warning
    if check["label"] and check["label"] != TEXT_LABELS[int(p >= 0.5)]:
        warning = "模型自由输出的标签与校准后方向相反，建议人工核对。" + warning
    return contrary, warning


def make_result(record, spans, calibration, score, generated):
    check = verify_decoding(record, generated)
    p = probability(score["margin"], calibration)
    conclusion = "证据不足" if 0.35 < p < 0.65 else ("偏向模型稿" if p >= 0.65 else "偏向人工稿")
    verified = check["verified"]
    public_report = report(record["observations"])
    if verified:
        # Only an exactly verified, public evidence report can be displayed.
        summary = generated["text"].partition("</think>")[0].removeprefix("<think>").strip()
        require(public_report == summary, "verification mismatch")
    else:
        summary = public_report
    analysis_source = "Qwen3 自由生成，已通过逐项核对" if verified else "自由输出未完全匹配，已用证据表重算"
    contrary, warning = warnings(record, check, p)
    return dict(
        model=BASE + " + Astra LoRA",
        native_thinking=True,
        lang=record["lang"],
        units=record.get("units"),
        text_sha256=record["text_sha256"],
        p_ai=p,
        p_display="高于 99.9%" if p > 0.999 else "低于 0.1%" if p < 0.001 else f"{p:.1%}",
        decision=conclusion,
        source=analysis_source,
        analysis=summary,
        leading_cues_conflict=contrary,
        evidence=exported_evidence(record, spans),
        reference_sources=record["reference_sources"],
        free_generation=check,
        score_method="核验后的分析前缀下，模型与人工两个词元的对数几率差，经独立校准集缩放",
        raw_margin=round(float(score["margin"]), 6),
        class_token_mass=round(float(score["class_mass"]), 6),
        warning=warning,
    )


def blocks(text, limit=8):
    """Cover all normalized paragraphs exactly once in at most eight adjacent blocks."""
    paragraphs = list(re.finditer(r"[^\n]+", text))
    n = len(paragraphs)
    count = min(limit, n)
    if count < 2:
        return
    for i in range(count):
        first = i * n // count
        last = (i + 1) * n // count - 1
        start, end = paragraphs[first].start(), paragraphs[last].end()
        remain = normalize(text[:start] + "\n\n" + text[end:])
        yield first + 1, last + 1, start, end, remain


def probe(text, local, tok, refs, calibration, original):
    """A controlled perturbation of the submitted text. The original result is never replaced."""
    text = normalize(text)
    jobs = {}
    tests = []
    skipped = 0
    for first, last, a, b, shorter in blocks(text):
        try:
            r = article(shorter, tok, refs)
        except ValueError:
            skipped += 1
            continue
        if r["lang"] != original["lang"]:
            skipped += 1
            continue
        jobs[r["id"]] = r
        tests.append((r["id"], first, last, a, b))
    predictions = predict(local, tok, list(jobs.values()), budget=6400) if jobs else {}
    effects = []
    for k, first, last, a, b in tests:
        score = predictions[k]
        p = probability(score["margin"], calibration)
        delta = original["p_ai"] - p
        effects.append(
            dict(
                paragraphs=[first, last],
                start=a,
                end=b,
                excerpt=text[a : min(b, a + 90)],
                remaining_text_sha256=jobs[k]["text_sha256"],
                probability_without=p,
                change_when_present=delta,
                margin_change_when_present=round(original["raw_margin"] - score["margin"], 6),
                threshold_flip=(original["p_ai"] >= 0.5) != (p >= 0.5),
            )
        )
    return dict(
        method="依次删除相邻整段，重算统计并重新评分。正差表示含该段时原文得分较高。篇幅和上下文也在变化，不能据此判定单段作者。",
        skipped=skipped,
        tested=len(effects),
        results=effects,
        crossed_threshold=any(e["threshold_flip"] for e in effects),
    )


def run(text, device, inspect_blocks=False):
    cal = load(CALIBRATION)
    require(
        cal["weights_sha256"] == hash_file(ADAPTER / "adapter_model.safetensors"), "权重与校准器版本不匹配"
    )
    require(
        cal["reference_sha256"] == hash_file(REFERENCES) and cal["system_sha256"] == sha(SYSTEM),
        "模型与参考数据版本不匹配",
    )
    local, tok = open_adapter(ADAPTER, device)
    refs = load(REFERENCES)
    row = article(text, tok, refs)
    generated = free_decode(local, tok, [row])[row["id"]]
    scored = predict(local, tok, [row])[row["id"]]
    result = make_result(row, row["spans"], cal["full"], scored, generated)
    if inspect_blocks:
        result["paragraph_check"] = probe(text, local, tok, refs, cal["full"], result)
    return result


def cli():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", type=Path, help="UTF-8 plain text")
    g.add_argument("--text")
    g.add_argument("--stdin", action="store_true")
    p.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--probe", action="store_true", help="删除相邻整段并重跑评分，最多八组")
    a = p.parse_args()
    try:
        text = (
            a.file.read_text("utf-8-sig")
            if a.file
            else a.text
            if a.text is not None
            else sys.stdin.buffer.read().decode("utf-8-sig")
        )
        if not text.strip():
            p.error("请提供非空的 UTF-8 正文。")
        result = run(text, a.device, a.probe)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{result['decision']}，模型稿概率 {result['p_display']}")
        print(result["analysis"])
        for e in result["evidence"]:
            print("·", reference_text(e))
        print(result["source"])
        if a.probe:
            checks = result["paragraph_check"]
            print(checks["method"])
            if not checks["results"]:
                print("没有可单独移除且保留足够正文的段落。")
            for row in sorted(checks["results"], key=lambda e: -abs(e["change_when_present"]))[:3]:
                a, b = row["paragraphs"]
                label = f"第 {a} 段" if a == b else f"第 {a} 至 {b} 段"
                print(
                    f"· 去掉{label}后为 {row['probability_without']:.2%}，原分减新分 {row['change_when_present'] * 100:+.2f} 个百分点。"
                )
        print(result["warning"])


if __name__ == "__main__":
    cli()
