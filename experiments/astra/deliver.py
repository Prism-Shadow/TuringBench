"""Produce a Chinese result note, an offline inference kit and a verifiable local example."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from zipfile import ZIP_DEFLATED, ZipFile

from analysis import RESULTS
from core import (
    BASE,
    BASE_REV,
    DATA,
    HERE,
    LOCALES,
    OUT,
    SOURCES,
    SPLITS,
    TASKS,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    uid,
    write,
)
from corpus import DOCS, PAIRS
from measurement import score
from supervision import REFERENCES, SFT

EX = OUT / "examples"
KIT = OUT / "detector-kit"
MODEL = OUT / "model"


def percent(x):
    return f"{x:.1%}"


def prepare_example():
    docs = index(DOCS)
    sources = index(SOURCES)
    cards = index(TASKS)
    tests = [p for p in read(PAIRS) if p["split"] == "test" and p["track"] == "astra" and p["lang"] == "zh"]
    case = min(tests, key=lambda x: uid("demo-before-evaluation", x["id"]))
    ai = docs[case["ai_id"]]
    h = docs[case["human_id"]]
    write(EX / "sample.txt", ai["text"] + "\n")
    write(EX / "historical.txt", h["text"] + "\n")
    save(
        EX / "pair.json",
        dict(
            pair=case,
            topic=cards[case["source_id"]],
            source_url=sources[case["source_id"]]["url"],
            historical=h,
            generated=ai,
        ),
    )
    print("Sample chosen by ID, independently of scores", case["id"], case["domain"])


def portable():
    for file in [
        "core.py",
        "evidence.py",
        "measurement.py",
        "model.py",
        "supervision.py",
        "discriminator.py",
    ]:
        write(KIT / "code" / file, (HERE / file).read_bytes())
    for file in (
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "calibration.json",
        "training.json",
    ):
        write(KIT / "model" / file, (MODEL / file).read_bytes())
    write(KIT / "data/reference.json", REFERENCES.read_bytes())
    write(KIT / "sample.txt", (EX / "sample.txt").read_bytes())
    write(
        KIT / "detect.py",
        '''"""Run the bundled detector without access to any benchmark originals."""
from pathlib import Path
import os
import sys
root=Path(__file__).resolve().parent
os.environ["TB_ASTRA_OUT"]=str(root)
sys.path.insert(0,str(root/"code"))
from discriminator import cli
if __name__=="__main__":
    cli()
''',
    )
    libs = [
        "torch",
        "transformers",
        "peft",
        "safetensors",
        "accelerate",
        "scikit-learn",
        "scipy",
        "numpy",
        "tokenizers",
    ]
    write(KIT / "requirements.txt", "".join(f"{name}=={version(name).split('+')[0]}\n" for name in libs))
    write(
        KIT / "README.md",
        f"""# TuringBench 单篇判别

包含 Qwen3-0.6B 的 LoRA 适配器、参考统计、校准器、离线代码和一份由 Astra 写的示例稿。包内没有历史文章、训练语料、作者名单或基础模型。

请使用 Python 3.11 和本地的 `Qwen/{BASE}`，训练所用版本为 `{BASE_REV}`。基础模型目录中需要原始权重、配置和分词器。以下命令在解压后的目录中运行。

```powershell
python -m pip install -r requirements.txt
$env:TB_ASTRA_BASE = "E:\\RSI\\lab\\models\\Qwen3-0.6B"
python detect.py --file sample.txt --json
python detect.py --file sample.txt --probe
```

将路径换成自己的本地模型目录，`sample.txt` 可替换为自己的 UTF-8 文本。有 CUDA 时默认使用显卡，也可指定 `--device cpu`。判别过程不联网。权重许可按基础模型发布条款执行。

`p_ai` 是在本批人工稿与模型稿等权条件下校准的估计。`free_generation.verified` 表示模型独立输出是否精确复现了证据摘要并给出有效标签。未通过时，`analysis` 会按原文和参考库重算。证据位置按归一化正文的零基开始、半开区间计数。`leading_cues_conflict` 表示前两项观察方向都和分数相反。`--probe` 会依次删除一组相邻段落，再从头打分，最多八组。它只检验分数对上下文和篇幅的敏感性。

适用范围仅经散文、小说、算法教程、工程博客和设计提案检验。跨题材复测中，英文问答漏判较多，历史论文摘要也有误报。请核对内容、写作过程和原始记录，勿凭概率处分作者。
""".replace("`", chr(96)),
    )
    files = sorted(
        p for p in KIT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
    )
    write(
        KIT / "SHA256SUMS", "".join(hash_file(f) + "  " + f.relative_to(KIT).as_posix() + "\n" for f in files)
    )
    target = OUT / "detector-kit.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for f in [*files, KIT / "SHA256SUMS"]:
            z.write(f, f.relative_to(KIT).as_posix())
    with ZipFile(target) as z:
        require(
            z.testzip() is None
            and not any(x.endswith(".jsonl") or "sources" in x or "historical" in x for x in z.namelist()),
            "bad deployment contents",
        )
    print("portable", target, target.stat().st_size, hash_file(target))


def sensitivity():
    from collections import defaultdict

    import numpy as np

    topics = index(RESULTS / "topic_pairs.jsonl")
    omit = {r["source_id"] for r in topics.values() if r["review"] and r["split"] == "test"}
    results = {"low_alignment_test_source_ids": sorted(omit)}
    for view in ("full", "matched"):
        pred = index(RESULTS / f"{view}_test.jsonl")
        cases = [r for r in pred.values() if r["source_id"] not in omit]
        bypair = {(r["pair_id"], r["y"]): r for r in pred.values()} if view == "matched" else {}
        values = defaultdict(lambda: defaultdict(list))
        for p in read(PAIRS):
            if p["split"] != "test":
                continue
            a, b = (
                [pred[p[q]] for q in ("human_id", "ai_id")]
                if view == "full"
                else [bypair[p["id"], j] for j in (0, 1)]
            )
            diff = b["p_ai"] - a["p_ai"]
            for key in ("all", p["track"]):
                values[key][p["source_id"]].append(1.0 if diff > 0 else 0.0 if diff < 0 else 0.5)
        rank = {k: float(np.mean([np.mean(by_sid[s]) for s in by_sid])) for k, by_sid in values.items()}
        results[view] = dict(
            excluding_review_sources=score(cases, "p_ai"),
            retained_sources=len({r["source_id"] for r in cases}),
            within_pair=rank,
        )
    save(RESULTS / "sensitivity.json", results)
    return results


def write_report():
    extra = sensitivity()
    counts = load(DATA / "counts.json")
    total = counts["all"]
    train = load(MODEL / "training.json")
    sft = load(SFT / "manifest.json")
    gen = load(DATA / "generation_audit.json")
    rev = load(DATA / "revision_audit.json")
    topic = load(RESULTS / "topic_audit.json")
    val = load(RESULTS / "verification.json")
    metrics = load(RESULTS / "metrics.json")
    full = metrics["full"]
    match = metrics["matched"]
    native = metrics["native"]["all"]
    preds = index(RESULTS / "full_test.jsonl")
    descriptions = {
        "p_ai": "微调模型与核验摘要",
        "p_base": "基础模型与核验摘要",
        "p_statistics": "统计判别器",
        "p_length": "只看篇幅及语种",
        "p_plain": "微调模型遮掉统计表和分析",
        "p_cues_only": "微调模型遮掉正文",
    }
    names = {
        "all": "合计",
        "track/astra": "Astra",
        "track/control": "Qwen2.5 对照稿",
        "track/transfer": "Qwen3-4B 未见正文生成器",
        "lang/zh": "中文",
        "lang/en": "英文",
    }
    for k, n in LOCALES.items():
        names["domain/" + k] = n
    names["domain/en-blog"] = "英文工程博客"
    names["domain/en-proposal"] = "英文设计提案"
    rows = []

    def line(text=""):
        rows.append(str(text))

    def table(header, body):
        line("| " + " | ".join(map(str, header)) + " |")
        line("|" + "|".join("---" for _ in header) + "|")
        for r in body:
            line("| " + " | ".join(map(str, r)) + " |")
        line()

    line("# TuringBench 文章对照实验")
    line()
    sup = OUT / "supplement"
    added = load(sup / "metrics.json") if (sup / "metrics.json").exists() else None
    line(
        f"主库有 {total['sources']:,} 份历史稿、{total['pairs']:,} 份生成稿，共 {total['documents']:,} 份独立文本。每份生成稿的题卡取自对应历史稿。原文仅供本机研究。"
    )
    if added:
        require(
            added["calibration_sha256"] == hash_file(MODEL / "calibration.json"),
            "supplemental calibration mismatch",
        )
        line()
        line(
            f"训练完成后追加 {added['metrics']['additional']['full']['generated']} 篇 Astra 稿。合并去重有 **{added['documents']:,} 份正文，{added['pairs']:,} 对稿件**。可浏览[全部稿件](all-2145.html)、[Astra 的 102 对稿件](astra-102.html)、[原始主库](dataset.html)或[训练样例](data/train-preview.json)。"
        )
    line()
    line(
        f"主测试集覆盖 {full['all']['sources']} 个题目、{full['all']['documents']} 篇稿件。微调后完整稿 AUC 为 {full['all']['methods']['p_ai']['auc']:.4f}，平衡准确率为 {percent(full['all']['methods']['p_ai']['balanced_accuracy'])}。等长切片 AUC 为 {match['all']['methods']['p_ai']['auc']:.4f}。下表中每个来源对人工稿、模型稿各贡献相同权重。"
    )
    line()
    if (RESULTS / "external.json").exists():
        ext = load(RESULTS / "external.json")["stats"]
        cross = ext["en-qa"]["eligible"]["qwen9"]
        paper = [v["methods"]["p_ai"]["fpr"] for v in ext["en-abstract"]["eligible"].values()]
        line(
            f"**换题材后，表现差异很大。** 沿用 0.5 阈值，{cross['generated']} 篇 Qwen3.5 英文问答中只检出 {round(cross['generated'] * cross['methods']['p_ai']['tpr'])} 篇。英文论文摘要的历史稿误报率为 {min(paper):.1%} 到 {max(paper):.1%}。详见[跨题材复测](results/external.md)。概率不能用来认定个人的写作方式。"
        )
        line()
    high_false = sum(d["y"] == 0 and d["p_ai"] >= 0.5 for d in preds.values())
    missed = sum(d["y"] == 1 and d["p_ai"] < 0.5 for d in preds.values())
    line(
        f"按每篇完整稿直接计数，0.5 阈值下历史稿误报 {high_false} 篇，生成稿漏判 {missed} 篇。分组等权的平衡准确率与直接计数的正确比例口径不同。"
    )
    line()
    line("## 独立测试")
    line()
    result = []
    for k, name in names.items():
        if k not in full:
            continue
        m = full[k]
        f = m["methods"]["p_ai"]
        interval = m.get("intervals", {}).get("p_ai", {}).get("auc_95")
        ci = "至".join(f"{x:.3f}" for x in interval) if interval else "样本不足"
        result.append(
            [
                name,
                m["sources"],
                m["generated"],
                f"{f['auc']:.3f}",
                ci,
                percent(f["balanced_accuracy"]),
                percent(f["fpr"]),
                f"{match[k]['methods']['p_ai']['auc']:.3f}",
            ]
        )
    table(
        ["测试范围", "题目", "模型稿", "完整 AUC", "95% 区间", "平衡准确率", "人工稿误报率", "等长 AUC"],
        result,
    )
    line(
        "95% 区间来自 1,500 次分组自助抽样。多份模型稿可能共用同一历史稿。体裁、语种和生成模型分组相互交叉。主测试里 Astra 只有 18 个题目，且题目偏短。Qwen3-4B 只在测试集写正文，但也曾提取全体题卡。"
    )
    line()
    line(
        "同题对比时，先看模型稿的概率是否高于配对历史稿。相同分数计半分，多份同题稿先在题内平均，再跨题平均。"
    )
    line()
    table(
        ["同题对比", "完整稿排序正确率", "等长切片排序正确率"],
        [
            [name, percent(extra["full"]["within_pair"][k]), percent(extra["matched"]["within_pair"][k])]
            for k, name in (
                ("all", "合计"),
                ("astra", "Astra"),
                ("control", "Qwen2.5 对照稿"),
                ("transfer", "Qwen3-4B 测试稿"),
            )
        ],
    )
    if added:
        line("## Astra 追加复测")
        line()
        line(
            "主库的 60 篇 Astra 稿分为训练 29、开发 4、校准 9、测试 18。选完模型后，从没有 Astra 稿的测试题中按体裁、目标篇幅分层抽取 42 题。对照稿依旧取自原历史库。新稿由同一 Codex 会话按题卡独立撰写，未进入拟合或校准。"
        )
        line()
        rows_extra = []
        for k, label in (("primary", "原测试"), ("additional", "训练后新增"), ("all", "合计")):
            d = added["metrics"][k]
            m = d["full"]["methods"]["p_ai"]
            u = d["units_by_language"]
            rows_extra.append(
                [
                    label,
                    d["full"]["sources"],
                    u["zh"]["ai_median"],
                    u["en"]["ai_median"],
                    f"{m['auc']:.3f}",
                    percent(m["balanced_accuracy"]),
                    percent(d["matched"]["methods"]["p_ai"]["balanced_accuracy"]),
                    f"{d['native']['verified']}/{d['native']['documents']}",
                ]
            )
        table(
            [
                "批次",
                "测试对数",
                "中文稿长度中位数",
                "英文稿词数中位数",
                "完整 AUC",
                "完整平衡准确率",
                "等长平衡准确率",
                "证据核验",
            ],
            rows_extra,
        )
        line(
            "两批题目没有重复，有两个署名或文档分组同时出现在两批测试中。合计 60 题属于 54 组，与训练组隔离。完整稿与等长切片来自同一批源文本，不能将它们当成独立的重复实验。Astra 稿来自同一会话及相似的题卡协议，实验无法说明其他用户、其他提示词或人工改写的表现。部分叙事、人物经历与对话为合成情节，不可当作史料。"
        )
        line()
        line(
            f"追加批次包含 {added['duplicate_historical_ids']} 篇此前测过的历史稿。重新分批评分的最大绝对概率差为 {added['repeat_human_max_delta']:.3g}。浏览器中的历史稿沿用第一次评分。详见[按体裁分组结果](supplement/metrics.json)。"
        )
        line()
    line("## 分数来自哪里")
    line()
    table(
        ["方法", "完整 AUC", "等长 AUC", "完整 Brier", "完整 ECE", "高分误报率"],
        [
            [
                title,
                f"{full['all']['methods'][k]['auc']:.3f}",
                f"{match['all']['methods'][k]['auc']:.3f}",
                f"{full['all']['methods'][k]['brier']:.3f}",
                f"{full['all']['methods'][k]['ece10']:.3f}",
                percent(full["all"]["methods"][k]["high_confidence_fpr"]),
            ]
            for k, title in descriptions.items()
        ],
    )
    line(
        "Brier 分数及 ECE 越低越好。高分误报率为历史稿中模型概率达到 90% 的比例。只看篇幅的基线在等长样本上的 AUC 应为 0.5。遮盖正文或统计表属于输入敏感性检查。两种遮盖都没有额外训练。"
    )
    line()
    for k in ("p_base", "p_statistics"):
        a, b = full["all"]["intervals"]["auc_difference_95"][k]
        diff = full["all"]["methods"]["p_ai"]["auc"] - full["all"]["methods"][k]["auc"]
        line(
            f"与{descriptions[k]}相比，完整稿 AUC 差为 {diff:+.3f}，95% 区间为 {a:+.3f} 至 {b:+.3f}。"
            + ("区间包含零，本轮不能确认优势。" if a <= 0 <= b else "")
        )
        line()
    blind = load(RESULTS / "blind_reconstruction.json")
    layout = load(RESULTS / "layout_probe.json")
    surface = load(RESULTS / "surface_test.json")
    line("## 结构和排版影响")
    line()
    line(
        f"不读取待检稿标签，仅用正文和对应的训练参考库，从头重建了 {blind['checked']:,} 条分析及评分输入。与实际送入模型的内容相比，差异为 {blind['different']} 条。训练样本只额外使用分组编号确定排除自身的参考库。这个检查不能排除时间、文体或清理方式造成的偏差。"
    )
    line()
    table(
        ["单独拟合的统计特征", "完整 AUC", "等长 AUC"],
        [
            [name, f"{surface['full'][k]:.3f}", f"{surface['matched'][k]:.3f}"]
            for k, name in (
                ("punctuation", "标点与数字"),
                ("structure", "句段长度及分布"),
                ("lexical", "局部词汇与重复"),
            )
        ],
    )
    old = layout["all"]["methods"]["p_ai"]
    new = layout["all"]["methods"]["p_single_paragraph"]
    line(
        f"把每篇稿件合并成一段，保留所有非空白字符，重新计算观察指标并用原权重和校准器评分。{layout['all']['documents']} 份测试稿中 {layout['flips']} 份跨过 0.5 阈值。AUC 从 {old['auc']:.3f} 变为 {new['auc']:.3f}，人工稿误报率从 {old['fpr']:.1%} 变为 {new['fpr']:.1%}。该实验只考察排版变化，改写文字后能否保持性能仍需另测。"
    )
    line()
    line("## 模型是否自己写出了依据")
    line()
    n = native["records"]
    line(
        f"重新加载适配器后，对 {n} 份完整测试稿逐篇开启 Qwen3 原生思考模式，自由生成，不预填分析内容。{native['closed']} 份正常闭合分析段，{native['parseable']} 份给出可读标签，{native['verified']} 份同时通过摘要逐字核验与标签格式检查，核验通过率为 {native['verified'] / n:.1%}。另有 {n - native['verified']} 份使用程序重算的依据。严格匹配可能把同义改写也记为失败。"
    )
    line()
    line(
        "训练目标是带反向线索的证据摘要。程序先提取可复算的统计线索，模型在此基础上组织分析。概率在统一的核验前缀后读取两个标签的分数，再按校准集缩放。自由生成的标签和概率方向可能有差异。输出未记录 Codex 创作时的内部思维，也无法证明摘要覆盖了判别模型内部的全部依据。"
    )
    line()
    if (RESULTS / "cue_alignment.json").exists():
        c = load(RESULTS / "cue_alignment.json")["main"]
        line(
            f"原始标签直接判对 {native['label_correct']}/{n}。其中 {c['decisions_disagree']} 份的原始标签与校准分数方向不同。另有 {c['conflicts']} 份的前两项统计线索都指向最终分数的反方向，已在浏览页标注。**指标复述准确不等于解释了模型为什么这样打分。** [主动删段的单篇示例](examples/result.json)中可以看到每次删段后的概率变化。"
        )
        line()
    if (RESULTS / "units_probe.json").exists():
        u = load(RESULTS / "units_probe.json")
        line("### 去除排版及大部分标点后")
        line()
        line(
            "对等长输入只保留计数单位。中文取全部汉字，英文按原分词规则提取单词和数字，统一小写并用空格连接。所有样本重新提取统计并按原等长校准器评分。这个处理会同时改变句法线索、段落、符号和部分内容，不能归因到单一因素。"
        )
        line()
        table(
            ["等长测试", "条目", "原平衡准确率", "简化后平衡准确率", "原 AUC", "简化后 AUC", "改变方向"],
            [
                [
                    name,
                    u[k]["documents"],
                    percent(u[k]["methods"]["p_ai"]["balanced_accuracy"]),
                    percent(u[k]["methods"]["p_units"]["balanced_accuracy"]),
                    f"{u[k]['methods']['p_ai']['auc']:.3f}",
                    f"{u[k]['methods']['p_units']['auc']:.3f}",
                    u[k]["flips"],
                ]
                for k, name in (
                    ("main", "主测试"),
                    ("main_zh", "主测试中文"),
                    ("main_en", "主测试英文"),
                    ("all_astra", "Astra 60 对"),
                )
            ],
        )
        line(
            "一些文章仍然有相对较高的排名，但概率已经无法沿用原阈值。请勿把极端分数当作作者身份的确定性证据。"
        )
        line()
    table(
        ["语种", "完整稿", "闭合分析段", "格式有效", "逐字核验通过", "原始标签正确"],
        [
            [
                s,
                metrics["native"][l]["records"],
                metrics["native"][l]["closed"],
                metrics["native"][l]["parseable"],
                metrics["native"][l]["verified"],
                metrics["native"][l]["label_correct"],
            ]
            for l, s in (("zh", "中文"), ("en", "英文"))
        ],
    )
    line("## 数据与训练")
    line()
    table(
        ["用途", "历史来源", "生成稿", "Astra", "本地对照", "反馈改稿", "跨模型测试"],
        [
            [
                name,
                counts[k]["sources"],
                counts[k]["pairs"],
                *[counts[k]["tracks"].get(q, 0) for q in ("astra", "control", "revision", "transfer")],
            ]
            for k, name in zip((*SPLITS, "all"), ("训练", "开发", "校准", "测试", "合计"))
        ],
    )
    line(
        f"从 {gen['historical_sources']} 份 2022 年以前的快照提取题卡。入库 {total['scope'].get('article', 0)} 份文章正文、{total['scope'].get('opening', 0)} 份小说开篇、{total['scope'].get('prose', 0)} 份技术说明正文，均包含人工稿与生成稿。为防止跨集合重复，排除了 {len(counts['source_quarantine'])} 个原文来源及 {len(counts['draft_quarantine'])} 份额外生成稿。正式集合未发现跨集合连续 80 个归一化字符重合。"
    )
    line()
    table(
        ["生成阶段", "尝试", "通过自动门槛", "未通过"],
        [[k, r["total"], r["accepted"], r["total"] - r["accepted"]] for k, r in gen["series"].items()],
    )
    line(
        f"对照组按原始题目逐次重试。表中列的是生成尝试，包含后续因跨集合重合而排除的稿件。离线写稿记录共 {gen['local_output_tokens']:,} 个输出词元，提取题卡另有 {gen['card_output_tokens']:,} 个。该统计不含 Codex 会话费用。"
    )
    line()
    line(
        f"训练采用 Qwen3-0.6B 和 LoRA。可训练参数 {train['trainable']:,} 个，秩 {train['recipe']['rank']}。每轮 {train['train_rows']:,} 条训练序列，包含完整稿 {sft['by_split']['full-train']['records']:,} 条和等长切片 {sft['by_split']['matched-train']['records']:,} 条。共 {train['recipe']['epochs']} 轮，累计处理 {train['tokens_processed']:,} 个非填充输入词元。按开发集预设规则选第 {train['selected']['epoch']} 轮。"
    )
    line()
    table(
        ["轮次", "开发集完整 AUC", "开发集等长 AUC", "开发集抽检核验率"],
        [
            [
                x["epoch"],
                f"{x['metrics']['full']['auc']:.3f}",
                f"{x['metrics']['matched']['auc']:.3f}",
                percent(x["free_generation"]["verified"]),
            ]
            for x in train["history"]
        ],
    )
    line("## 改稿与题材")
    line()
    line(
        f"训练集发出 {rev['requests']} 份改稿请求，其中 {rev['accepted']} 份通过基础筛查。冻结的统计判别器对 {rev.get('all', {}).get('decreased', 0)} 份改稿给出了更低的模型稿分数。其中 {rev['identical']} 份原样返回，另有 {rev['accepted'] - rev['identical'] - rev['retained']} 份与旧稿过于相似。去重后 {rev['retained']} 份中有 {rev['all_unique']['decreased']} 份得分下降。分数下降不代表文章质量提高。选择原本高分的稿件也可能造成回归均值。"
    )
    line()
    table(
        ["选稿方式", "稿件数", "分数下降", "平均对数几率变化"],
        [
            [label, rev[k]["n"], rev[k]["decreased"], f"{rev[k]['mean_delta']:+.3f}"]
            for k, label in (
                ("high", "优先高分"),
                ("hash", "固定顺序抽取"),
                ("high_unique", "优先高分并去重"),
                ("hash_unique", "固定顺序抽取并去重"),
            )
            if k in rev
        ],
    )
    t = topic["groups"]["all"]
    line(
        f"独立题材检查中，{t['article_to_historical']['above_median']} 份模型稿与配对历史稿的相似度高于同体裁其他历史稿的中位数。{t['flagged']} 对在三项相似度检查中至少一项处于后 10%，建议人工复核。具体条目在 [topic_pairs.jsonl](results/topic_pairs.jsonl)，这些标记没有参与训练或选模。"
    )
    line()
    line(
        f"抽查发现，题目 55b76e280d5173901ef24c30 的编辑器教程被改写成了快速排序教程。主结果保留全部冻结样本。另做一次敏感性检查，移出题材排名偏低的 {len(extra['low_alignment_test_source_ids'])} 个测试来源和所有同题稿。其余 {extra['full']['retained_sources']} 个题目的完整稿 AUC 为 {extra['full']['excluding_review_sources']['auc']:.3f}，等长 AUC 为 {extra['matched']['excluding_review_sources']['auc']:.3f}。这个子集不用于训练、校准或选模。"
    )
    line()
    if added:
        omit_id = "fe02befe04aaf35336fb3aec"
        audited = score([d for d in preds.values() if d["source_id"] != omit_id], "p_ai")
        line(
            f"追加复测时发现题卡 {omit_id} 将 OI Wiki 投稿说明的文件名 htc 理解成了手机品牌。自动题材检查没有标出这一项。浏览页标出了对应的三份生成稿。主测试保留原样，另行去掉这一题后完整稿 AUC 为 {audited['auc']:.4f}。做严格的同题内容比较时，可使用 [排除已知偏题稿的配对表](supplement/pairs-reviewed.jsonl)。"
        )
        line()
    line("## 文风观察")
    line()
    line(
        "以下数值来自等长测试样本，按来源配对。差值为模型稿减历史稿。观察到频率差异不能说明某种写法本身有缺陷。其他体裁和生成器的方向可能不同。"
    )
    line()
    ar = list(read(RESULTS / "paired_differences.jsonl"))
    table(
        ["语种", "指标", "历史稿均值", "生成稿均值", "差值", "95% 区间"],
        [
            [
                "中文" if a["scope"] == "lang/zh" else "英文",
                a["name"],
                f"{a['historical']:.3f}",
                f"{a['generated']:.3f}",
                f"{a['difference']:+.3f}",
                f"{a['low']:+.3f} 至 {a['high']:+.3f}",
            ]
            for a in ar
            if a["metric"] in ("para_spread", "bigram", "lex", "link", "open")
            and a["view"] == "matched"
            and a["scope"].startswith("lang/")
        ],
    )
    line(
        "实际内容还要读原文。比如 [Astra 对照页](astra-60.html) 的《灯火庐州》配对稿，开头叙述者已随车离开，末段却说自己被遗忘在原地。这是一处需要复核的叙事矛盾，不能据此推断其他稿件也有同类问题。"
    )
    line()
    if (RESULTS / "external.json").exists():
        ext = load(RESULTS / "external.json")
        plan = load(RESULTS / "external_plan.json")
        require(
            ext["plan_sha256"] == hash_file(RESULTS / "external_plan.json")
            and ext["calibration_sha256"] == hash_file(MODEL / "calibration.json")
            and ext["weights_sha256"] == train["selected"]["weights_sha256"],
            "external check mismatch",
        )
        line("## 换到问答和论文摘要")
        line()
        line(
            f"另取旧实验中有历史记录的 {plan['candidates']:,} 道测试题，逐题核对来源和原文。三个生成器合计保留 {plan['accepted_pairs']:,} 对等长片段。权重、阈值、参考统计和校准参数全部沿用。下表列出各自符合条件的样本，横向比较请看[相同题目上的复测](results/external.md)。"
        )
        line()
        body = []
        for task in ("zh-qa", "en-qa", "en-abstract"):
            for generator, d in ext["stats"][task]["eligible"].items():
                p = d["methods"]["p_ai"]
                ci = d.get("intervals", {}).get("p_ai", {}).get("auc_95")
                body.append(
                    [
                        plan["tasks"][task],
                        plan["models"][generator],
                        d["sources"],
                        f"{p['auc']:.3f}",
                        " 至 ".join(f"{t:.3f}" for t in ci) if ci else "样本不足",
                        percent(p["balanced_accuracy"]),
                        percent(p["fpr"]),
                        percent(p["tpr"]),
                    ]
                )
        table(
            ["任务", "生成器", "配对", "AUC", "95% 区间", "平衡准确率", "人工稿误报率", "模型稿检出率"], body
        )
        line(
            "不同题材下的误报率和漏报率比单个汇总分数更值得关注。中文 Ministral 生成中有大量截断，余下样本较少，只作描述。跨题材复测仅检验分数，没有评估这些问答和摘要的分析生成质量。"
        )
        line()
    line("## 可能误判的稿件")
    line()
    mis = []
    for origin, desc in ((0, "历史稿高分"), (1, "模型稿低分")):
        subset = sorted(
            [r for r in preds.values() if r["y"] == origin], key=lambda x: x["p_ai"], reverse=origin == 0
        )
        for r in subset[:3]:
            mis.append(
                [
                    desc,
                    r["id"],
                    r["domain"],
                    r["model"] or "历史稿",
                    percent(r["p_ai"]),
                    "误判" if int(r["p_ai"] >= 0.5) != r["y"] else "判对",
                ]
            )
    table(["挑选规则", "对照页查找编号", "体裁", "来源", "模型稿概率", "按 0.5 判断"], mis)
    line(
        "历史稿与 AI 稿的年代、题材和编辑流程不完全相同。题卡和清理规则也会影响分数。没有评测多人协作、人工修改 AI 稿、AI 润色人稿或任意其他媒介。请用结果辅助抽查，不要凭概率对个人作认定。"
    )
    line()
    line("## 如何复核")
    line()
    line(
        f"已核对 {val['documents']:,} 份正文、{val['supervised_examples']:,} 条监督记录和 {val['native_outputs']} 次自由输出。单篇命令见 [使用说明](README.md)，流程见 [实验方法](METHOD.md)，逐项数字在 [metrics.json](results/metrics.json)。"
    )
    write(OUT / "REPORT.md", "\n".join(rows) + "\n")
    write(OUT / "README.md", (HERE / "LOCAL.md").read_bytes())
    write(OUT / "METHOD.md", (HERE / "METHOD.md").read_bytes())
    for suffix in ("full", "matched"):
        records = list(read(RESULTS / f"{suffix}_test.jsonl"))
        keys = [
            "id",
            "source_id",
            "domain",
            "model",
            "phase",
            "y",
            "p_ai",
            "p_base",
            "p_statistics",
            "p_length",
            "p_plain",
            "p_cues_only",
        ]
        write(
            RESULTS / f"{suffix}_test.tsv",
            "\ufeff"
            + "\t".join(keys)
            + "\n"
            + "".join(
                "\t".join(str(r[k]) if r[k] is not None else "historical" for k in keys) + "\n"
                for r in records
            ),
        )
    print("report", OUT / "REPORT.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--example", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if args.example:
        prepare_example()
    else:
        write_report()
        if not args.report_only:
            portable()
