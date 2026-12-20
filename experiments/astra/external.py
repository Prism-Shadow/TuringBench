"""Frozen secondary out-of-genre check. Never adds any article to the training or primary test set."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from core import (
    LAB,
    OUT,
    canon,
    dump,
    hash_file,
    load,
    normalize,
    read,
    require,
    save,
    save_rows,
    sha,
    size,
    uid,
    write,
)
from corpus import DOCS, strict_cut
from evidence import language

OLD = LAB / "work"
PAST = OLD / "challenge/merged.jsonl.gz"
RESULTS = OUT / "results"
PLAN = RESULTS / "external_plan.json"
MODELS = {"glm9": "GLM-4-9B", "ministral14": "Ministral-3-14B", "qwen9": "Qwen3.5-9B"}
TASKS = {"zh-qa": "中文问答", "en-qa": "英文问答", "en-abstract": "英文论文摘要"}
RESERVED = ("<|", "<think>", "</think>", "〈结束〉", "〈材料〉")


def anchors():
    # A common run of 80 symbols must contain a 72-symbol anchor at a multiple of 9.
    seen = set()
    for r in read(DOCS):
        if r["split"] == "train":
            s = canon(r["text"])
            seen.update(s[i : i + 72] for i in range(0, len(s) - 71, 9))
    return seen


def eligible(orig, past, key, known):
    lang = orig["lang"]
    if past["audit"][key]["clipped"]:
        return "generation_clipped", None
    a, b = (normalize(x) for x in (orig["human"], past["variants"][key]))
    n = min(500 if lang == "zh" else 280, size(a, lang), size(b, lang))
    if n < (120 if lang == "zh" else 90):
        return "short", None
    bodies = [strict_cut(x, lang, n) for x in (a, b)]
    if any(language(x) != lang for x in bodies):
        return "language", None
    if any(s in x for x in bodies for s in RESERVED):
        return "reserved", None
    clear = [canon(x) for x in bodies]
    if clear[0] == clear[1]:
        return "identical", None
    if any(x[i : i + 72] in known for x in clear for i in range(len(x) - 71)):
        return "shared_with_train", None
    require(all(size(x, lang) == n and normalize(x) == x for x in bodies), "unit mismatch")
    return "eligible", (n, bodies)


def plan():
    lookup = {r["case"]: r for r in read(PAST) if r["split"] == "test"}
    known = anchors()
    cases, articles = {}, {}
    status, provenance = defaultdict(Counter), defaultdict(Counter)
    rows = []
    for name in ("qa", "abstracts"):
        for orig in read(OLD / f"{name}.jsonl.gz"):
            case = orig["case"]
            if case not in lookup:
                continue
            prev = lookup[case]
            require(orig["split"] == "test" and orig["year"] < 2022, "non-test or late source")
            require(all(prev[f] == orig[f] for f in ("human", "lang", "group")), "untraceable source")
            require(case not in cases and orig["source"] and orig["locator"], "bad provenance")
            task = orig["lang"] + ("-qa" if name == "qa" else "-abstract")
            cases[case] = task
            provenance[task][orig["year"]] += 1
            for key in MODELS:
                reason, match = eligible(orig, prev, key, known)
                status[task + "/" + key][reason] += 1
                if not match:
                    continue
                n, docs = match
                for y, text in enumerate(docs):
                    digest = sha(text)
                    articles[digest] = text
                    rows.append(
                        dict(
                            id=uid(case, key, y),
                            source_id=case,
                            group=orig["group"],
                            y=y,
                            track=key,
                            year=orig["year"],
                            task=task,
                            units=n,
                            text_sha256=digest,
                        )
                    )
    require(len(set(r["id"] for r in rows)) == len(rows), "id collision")
    require(len(status) == len(TASKS) * len(MODELS), "incomplete cross-genre test")
    summary = dict(
        schema=1,
        models=MODELS,
        tasks=TASKS,
        candidates=len(cases),
        historical_years={k: {str(y): i for y, i in sub.items()} for k, sub in provenance.items()},
        accepted_pairs=len(rows) // 2,
        unique_scoring_inputs=len(articles),
        filters=dict(status),
        membership_sha256=sha(dump(rows)),
        input_hashes={
            p.name: hash_file(p) for p in (PAST, OLD / "qa.jsonl.gz", OLD / "abstracts.jsonl.gz", DOCS)
        },
    )
    if PLAN.exists():
        require(summary == load(PLAN), "external membership or input file changed")
    return summary, rows, articles


def run_evaluation(rows, articles):
    from discriminator import article
    from measurement import probability, summary
    from model import ADAPTER, CALIBRATION, open_adapter, predict, seed_all
    from supervision import REFERENCES, SYSTEM

    seed_all()
    cal = load(CALIBRATION)
    require(
        cal["weights_sha256"] == hash_file(ADAPTER / "adapter_model.safetensors")
        and cal["reference_sha256"] == hash_file(REFERENCES)
        and cal["system_sha256"] == sha(SYSTEM),
        "bundle mismatch",
    )
    ref = load(REFERENCES)
    model, tok = open_adapter()
    scores = {}
    ordered = sorted(articles)
    for i in range(0, len(ordered), 256):
        jobs = []
        for digest in ordered[i : i + 256]:
            r = article(articles[digest], tok, ref)
            require(r["text_sha256"] == digest, "article normalization difference")
            jobs.append(dict(id=digest, prompt=r["prompt"], supervised_analysis=r["supervised_analysis"]))
        scores.update(predict(model, tok, jobs, budget=7800))
        print("external", len(scores), "of", len(articles), flush=True)
    for r in rows:
        margin = scores[r["text_sha256"]]["margin"]
        r.update(margin=margin, p_ai=probability(margin, cal["matched"]))
    save_rows(RESULTS / "external_predictions.jsonl.gz", rows)
    stats = {}
    for task in TASKS:
        per = {k: [r for r in rows if r["task"] == task and r["track"] == k] for k in MODELS}
        intersection = set.intersection(*[{r["source_id"] for r in group} for group in per.values()])
        stats[task] = dict(
            eligible={k: summary(v, ["p_ai"], 1500) for k, v in per.items()},
            common={
                k: summary([r for r in v if r["source_id"] in intersection], ["p_ai"], 1500)
                for k, v in per.items()
            }
            if intersection
            else {},
        )
    save(
        RESULTS / "external.json",
        dict(
            plan_sha256=hash_file(PLAN),
            calibration_sha256=hash_file(CALIBRATION),
            weights_sha256=cal["weights_sha256"],
            stats=stats,
        ),
    )
    report(stats)


def report(stats):
    info = load(PLAN)
    lines = [
        "# 跨题材复测",
        "",
        f"从旧实验的独立测试部分找到 {info['candidates']:,} 个有 2022 年前来源记录的题目。"
        f"逐个比对历史正文与原始样本后，按三个生成器分别筛选，共有 {info['accepted_pairs']:,} 对等长切片，"
        f"去除重复输入后实际评分 {info['unique_scoring_inputs']:,} 条。相同人工稿可以与多个模型稿配对。",
        "",
        "中文问答来自百科问答和 WebText，英文问答来自 ELI5，英文论文摘要来自 arXiv。"
        "剔除生成中途截断、有效长度不足、语言不符、含保留标记、两稿相同或与训练稿共享长片段的配对。"
        "中文每对取前 120 至 500 个汉字，英文取前 90 至 280 个单词，停在两稿共同可用的长度上限。"
        "使用上一阶段锁定的权重、参考库和等长切片校准器，没有在这些数据上重新选模型或定阈值。",
        "",
        "下表以 0.5 为阈值。误报指历史稿被标成模型稿。置信区间按原项目的分组编号抽样 1,500 次。"
        "同题材下各生成器能保留的题目不同，直接比较模型时应看第二张表。小样本的区间可能很宽。",
        "",
    ]
    for key, label in (
        ("eligible", "各生成器全部符合条件的配对"),
        ("common", "三个生成器都有合格稿的同一批题目"),
    ):
        lines += [
            "## " + label,
            "",
            "|题材|生成模型|配对|AUC|95% 区间|平衡准确率|历史稿误报率|模型稿检出率|",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
        for task, title in TASKS.items():
            for m, values in stats[task][key].items():
                p = values["methods"]["p_ai"]
                ci = values.get("intervals", {}).get("p_ai", {}).get("auc_95")
                ci_text = f"{ci[0]:.3f} 至 {ci[1]:.3f}" if ci else "样本不足"
                lines.append(
                    f"|{title}|{MODELS[m]}|{values['sources']}|{p['auc']:.3f}|{ci_text}|"
                    f"{p['balanced_accuracy']:.1%}|{p['fpr']:.1%}|{p['tpr']:.1%}|"
                )
        lines.append("")
    lines += [
        "这次只检查跨题材的概率排序与误报，没有在这些样本上核验自由生成的分析。"
        "题库、筛选和评分协议均与其他实验有差别。结果不能与旧实验的 AUC 直接相减。",
        "",
        "筛选记录在 [external_plan.json](external_plan.json)。[逐条分数](external_predictions.jsonl.gz) 只保存编号、摘要值和评分，不含正文。",
    ]
    write(RESULTS / "external.md", "\n".join(lines) + "\n")
    print(
        "external_results",
        dump(
            {
                t: {k: v["methods"]["p_ai"]["auc"] for k, v in sub["eligible"].items()}
                for t, sub in stats.items()
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    pre, selected, docs = plan()
    if args.plan:
        if not PLAN.exists():
            save(PLAN, pre)
        print("screened", pre["candidates"], "eligible pairs", pre["accepted_pairs"], "unique", len(docs))
        print("filters", dump(pre["filters"]))
    else:
        require(PLAN.exists(), "Run external.py --plan first")
        run_evaluation(selected, docs)
