"""Command line for one local material, an anonymized test example, or the local interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import counts as c
from . import genres
from .catalog import DATA, DOMAINS, domain_table, schema
from .classify import Detector, file_observation, panel_observation, text_observation
from .common import read
from .decision import saved_script


class Recorded(dict):
    """A measurement vector and a script hint for the refusal gate only."""

    script = None


def replay_observation(domain, index, side):
    """Look up measurements, then send only the chosen vector to the detector."""
    if domain not in DOMAINS or index < 0 or side not in (0, 1):
        raise ValueError("无效的领域、行号或样本位置")
    cols = schema(domain)["columns"]
    rows = (r for r in read(DATA / f"{domain}.jsonl.gz") if r["split"] == "test")
    for i, row in enumerate(rows):
        if i == index:
            obj = Recorded(zip(cols, row["x"][side], strict=True))
            obj.script = saved_script(domain, row["case"], side)
            return domain, obj, [], None
    raise ValueError("所选领域没有该测试行号，行号从 0 开始")


def saved_result(sample, prior=0.5):
    """Public holdout replay requires no base model, network or numeric dependencies."""
    from .common import uid
    from .evidence import VERSION
    from .influence import annotate, saved
    from .predictions import replay

    d, stats, _, _ = sample
    x = [stats[k] for k in schema(d)["columns"]]
    item = replay(d)[uid(VERSION, d, x)]
    result = Detector().report(
        d, x, item["codes"], item["margin"], prior, script=getattr(stats, "script", None)
    )
    result["replayed"] = True
    from .classify import artifacts

    s, _, settings, _ = artifacts(d)
    annotate(result, saved(d, x), settings["lora"], s)
    result["limits"].insert(0, "正在复现保存的微调模型评估记录，未重新加载模型。")
    from .typicality import attach

    return attach(result, stats)


def percent(value):
    from .brief import percent as show

    return show(value)


def summary(r, *, standalone=True):
    from .field_guide import NOTES

    def review_step():
        suggestion = NOTES.get(r["domain"]) if standalone and not r.get("candidates") else None
        return ["", "人工复核建议 · 未参与评分", suggestion[2]] if suggestion else []

    if r["engine"] == "counts":
        from .brief import attach

        return attach(r, standalone=standalone)["brief"]["text"]
    if r["engine"] == "agreement":
        from .joint_text import LABELS
        from .joint_text import describe as outline

        lines = outline(r)
        for name, reader in r["readers"].items():
            lines.extend(["", LABELS[name], summary(reader, standalone=False)])
        lines.extend(review_step())
        return "\n".join(lines)

    from .bands import describe

    labels = domain_table()
    lines = [
        f"{r['domain_zh']}  /  {r['engine']}  /  {r['conclusion']}",
        f"模型来源条件估计  {percent(r['probability'])}    设定先验  {percent(r['prior'])}",
    ]
    if r["flags"]:
        lines.append("暂不判定，" + "、".join(r["flags"]) + "。数值仅供研究。")
    from . import ending_check, group_alerts, script_note, transfer_note, typicality

    lines.extend(ending_check.lines(r))
    lines.extend(typicality.lines(r))

    comparison = transfer_note.study(r["domain"], r["engine"])
    if comparison:
        lines.extend(transfer_note.lines(comparison))
    if standalone and r["engine"] == "review" and not r.get("candidates"):
        from . import selection_bounds

        if info := selection_bounds.context(r["domain"], r["decision"], r["prior"]):
            lines.extend(selection_bounds.lines(info))
    if r["candidates"]:
        lines.append(
            "候选领域  "
            + "  ".join(
                f"{labels[t['domain']]['label']} {percent(t['probability'])}" for t in r["candidates"]
            )
        )
    for title, key in [("支持模型来源的线索", "for_model"), ("相反线索", "against_model")]:
        lines.extend(["", title])
        entries = r["evidence"][key]
        if not entries:
            lines.append("  无可报告的信号")
        for e in entries:
            if "neutral" in e:
                lines.append(f"  片段 {e['index']}  {e['excerpt']}")
                lines.append(
                    f"    对数几率贡献 {e['effect']:+.3f}，该段贡献归零后为 {percent(e['neutral'])}。"
                )
                if e["perturbations"]:
                    x = max(e["perturbations"], key=lambda t: abs(t["probability_change"]))
                    lines.append(f"    段内试删「{x['excerpt']}」后为 {percent(x['without'])}。")
                continue
            if "fragment" in e:
                source = "初选获支持" if e["confirmed"] else "删段复核发现"
                lines.extend(
                    [
                        f"  片段 {e['fragment']}  {e['excerpt']}",
                        f"    {source}，删除后为 {percent(e['without'])}，完整值减去删段值为 {100 * e['probability_change']:+.2f} 个百分点。",
                    ]
                )
                continue
            a, b = e["training_bin"]
            low = f"{a:.5g}" if a is not None else "−∞"
            high = f"{b:.5g}" if b is not None else "∞"
            info = f"  {e['measurement']}  {e['value']:.5g}  贡献 {e['effect']:+.3f}"
            if e.get("examples"):
                info += "  匹配 " + "、".join(e["examples"])
            lines.extend(
                [
                    info,
                    f"    落入 [{low}, {high}) 的训练样本占比  模型 {percent(e['model_frequency'])}  人类 {percent(e['human_frequency'])}",
                ]
            )
            if trial := e.get("ablation"):
                lines.append(f"    移除此项后为 {percent(trial['without'])}。{trial['description']}。")
    if check := r.get("word_check"):
        lines.extend(["", "词句与同段对照", check["note"], "重读原稿  " + percent(check["base"])])
        for t in check["tests"]:
            sample = t["cohort"]
            side = "偏模型" if t["direction"] == "model" else "偏人类"
            lines.extend(
                [
                    f"  片段 {t['fragment']} · {t['title']} · 训练对照{side}  {t['status']}。",
                    f"    相近训练稿中有这类表达  模型 {sample['model']}/{sample['pairs']}  人类 {sample['human']}/{sample['pairs']}",
                    f"    试删「{t['target']}」后为 {percent(t['without'])}。另删同段的「{t['control']}」后为 {percent(t['placebo'])}。",
                ]
            )
    if extra := r.get("surface_reference"):
        lines.extend(["", "同领域语料参照", r["surface_note"]])
        if context := r.get("peers"):
            lines.append(context["summary"])
            if context["warning"]:
                lines.append(context["warning"])
        for label, side in (("偏模型", "for_model"), ("偏人类", "against_model")):
            for e in extra[side]:
                words = "、".join(e.get("examples", []))
                note = "  匹配 " + words if words else ""
                lines.append(
                    f"  {label}  {e['measurement']}  {e['value']:.5g}{note}  同档模型 {percent(e['model_frequency'])}，人类 {percent(e['human_frequency'])}"
                )
                if check := e.get("peers"):
                    lines.append("    " + check["note"])
        if "unadjusted_length_probability" in r:
            lines.append("  原有校准估计  " + percent(r["unadjusted_length_probability"]))
    if ledger := r.get("ledger"):
        lines.extend(["", "逐段复算", ledger["note"]])
        for t in ledger["items"]:
            lines.append(
                f"  {t['index']}  {t['units']} 个字词，原分 {t['margin']:+.4f}，权重 {percent(t['weight'])}，贡献 {t['effect']:+.4f}"
            )
        lines.append(
            f"  含先验截距 {ledger['intercept']:+.4f}，合计 {ledger['log_odds']:+.4f}，估计为 {percent(ledger['probability'])}。"
        )
        rank = r["group_check"]
        lines.append(
            f"  {rank['groups']} 个校准组，人类高分尾部排名 {percent(rank['human_tail'])}，模型低分尾部排名 {percent(rank['model_tail'])}。"
        )
    if photo := r.get("photo_review"):
        lines.extend(["", "普通照片视觉复核  " + photo["conclusion"]])
        for v in photo["views"]:
            lines.append(f"  {v['description']}  {percent(v['probability'])}")
    if check := r.get("archive_check"):
        lines.append(
            "  旧照片上尾排名  "
            + "  ".join(f"{v['source']} {v['rank']:.2%}（{v['n']} 张）" for v in check["by_source"])
        )
    m = r["test"]
    repeated = group_alerts.context(r["domain"], r["engine"])
    lines.extend(
        [
            "",
            r["evidence_note"],
            *describe(r.get("score_band")),
            *script_note.lines(script_note.context(r)),
            f"同领域测试  {m['real']} 对 / {m['groups']} 组    AUC {m['auc']:.3f}    可判定 {percent(m['coverage'])}",
            f"仅用校准阈值时，误报 {percent(m['fpr'])}，检出 {percent(m['tpr'])}。",
            f"应用拒判规则后，误报 {percent(m['issued_fpr'])}，检出 {percent(m['issued_tpr'])}。评估假设两种来源各半，人工指定领域。",
            *([repeated["note"]] if repeated else []),
            *r["limits"],
            r["caution"],
            *review_step(),
        ]
    )
    return "\n".join(lines)


def parser():
    p = argparse.ArgumentParser(
        prog="turingbench-origin", description="在本地分析素材。默认使用微调模型和各半先验。"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="列出支持的领域")
    group.add_argument("--text", metavar="TEXT", help="一段文字或操作 JSON，用 - 从标准输入读取")
    group.add_argument("--file", type=Path, help="UTF-8 文本、事件、图片、演示 PDF、音频或视频路径")
    group.add_argument("--batch", type=Path, help="逐行读取本地 JSONL 材料清单，默认只保存摘要")
    p.add_argument("--out", type=Path, help="--batch 的新输出文件，按输入行号记录 JSONL 结果")
    group.add_argument("--panels", type=Path, nargs="+", help="按故事顺序给出 6 至 8 张分镜图路径")
    group.add_argument("--sample", choices=c.NAMES, help="用内置去标识测试数据复现一次预测")
    group.add_argument("--serve", action="store_true", help="仅在本机浏览器提供交互分析")
    p.add_argument("--page", type=int, default=1, help="海报或演示 PDF 的页码，从 1 开始")
    p.add_argument("--domain", choices=["auto", *c.NAMES], default="auto", help="已知题材时建议指定")
    p.add_argument("--index", type=int, default=0, help="--sample 的域内测试行号，从零起")
    p.add_argument("--side", choices=["human", "ai"], default="ai", help="--sample 取配对的哪一份")
    p.add_argument("--prior", type=float, default=0.5, help="模型来源先验，开区间 (0,1)")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="输出包含片段的完整 JSON")
    output.add_argument("--brief", action="store_true", help="输出不含素材原文和文件名的中文核对摘要")
    p.add_argument("--replay", action="store_true", help="--sample 复现已有记录，无需下载模型")
    p.add_argument(
        "--engine",
        choices=["review", "lora", "reference", "direct", "passages", "agreement", "archive", "counts"],
        help="默认复核模式，也可选中文计数说明 counts、跨域微调、统计对照、原文微调、历史版原文微调、逐段评分或两种读法核对",
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--base", type=Path, help="本地 Qwen3-0.6B 固定版本路径")
    p.add_argument("--port", type=int, default=8712, help="--serve 的本机端口")
    p.add_argument("--open-browser", action="store_true", help="启动 --serve 后在浏览器打开本机页面")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.open_browser and not args.serve:
        p.error("--open-browser 只用于 --serve")
    if bool(args.batch) != bool(args.out):
        p.error("--batch 和 --out 必须一起使用")
    if args.list:
        info = domain_table()
        if args.engine == "counts":
            info.update({k: dict(label=v, family="supplement") for k, v in genres.LABELS.items()})
        print(
            json.dumps(info, ensure_ascii=False, indent=2)
            if args.json
            else "\n".join(f"{d:23} {row['label']}" for d, row in info.items())
        )
        return
    d = args.domain if args.domain != "auto" else None
    if not args.engine:
        args.engine = "lora" if args.sample else "review"
    if args.page != 1 and not args.file:
        p.error("--page 只用于 --file 读取本地 PDF")
    if (d in genres.LABELS or args.sample in genres.LABELS) and args.engine != "counts":
        p.error("新增英文文类请加 --engine counts")
    if args.replay and (not args.sample or args.engine not in ("lora", "counts")):
        p.error("--replay 仅用于 --sample 复现微调模型的已保存输出")
    if args.engine in ("direct", "review", "passages", "agreement", "archive") and args.sample:
        p.error("复核或读文模型需要原材料，内置样本只含数值")
    if os.name == "nt":
        # Read tensors sequentially on Windows to limit peak committed memory.
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    detector = Detector(args.engine, args.device, args.base)
    try:
        if args.batch:
            from .batch import run

            counts = run(detector, args.batch, args.out, prior=args.prior, domain=d, full=args.json)
            print(
                f"处理 {counts.total()} 行，疑似模型 {counts['model']}，更接近人类 {counts['human']}，"
                f"证据不足 {counts['uncertain']}，失败 {counts['error']}。逐行结果已写入新文件。"
            )
            if counts["error"]:
                p.exit(1)
            return
        if args.serve:
            from .local import serve

            return serve(detector, args.port, open_browser=args.open_browser)
        if args.text is not None:
            sample = text_observation(sys.stdin.read(40001) if args.text == "-" else args.text, d)
        elif args.file:
            sample = file_observation(args.file, d, args.page)
        elif args.panels:
            if d and d != "storyboard":
                raise ValueError("分镜图片请指定 storyboard")
            sample = panel_observation(args.panels)
        else:
            if d and d != args.sample:
                raise ValueError("测试样本的领域与 --domain 不一致")
            if args.engine == "counts":
                from .counts_app import sample as count_sample

                sample, case = count_sample(args.sample, args.index, int(args.side == "ai"))
            else:
                sample = replay_observation(args.sample, args.index, int(args.side == "ai"))
        if args.replay and args.engine == "counts":
            from .counts_app import review

            result = review(sample, args.prior, record=(case, int(args.side == "ai")))
        else:
            result = saved_result(sample, args.prior) if args.replay else detector.predict(sample, args.prior)
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        p.exit(2, f"分析失败  {exc}\n")
    if args.json or args.brief:
        from .brief import attach

        result = attach(result)
        print(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
            if args.json
            else result["brief"]["text"]
        )
    else:
        print(summary(result))


if __name__ == "__main__":
    main()
