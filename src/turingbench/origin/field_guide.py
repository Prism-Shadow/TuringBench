"""Join the 24 original questions to two published comparisons and a concrete review step."""

from __future__ import annotations

import csv
import json
from functools import lru_cache

from .catalog import CORE, RESULTS, load_json
from .common import RELEASE
from .study_scope import read_scope

DATA = RESULTS / "field-guide.json"
DOCUMENT = RELEASE / "FINDINGS.md"
# Second comparison, interpretation, a concrete way to inspect a new work, and a supporting investigation.
# These are retrospective reading notes. They do not affect any decisions.
NOTES = {
    "slide-aesthetics": (
        "weak_ink",
        "小样本里的叠印和明暗差，都不足以确定哪方更好。另批会议内页中，重排后大字块更少排在上方。",
        "把页面缩小到一屏，先找第一眼会读到的句子。确认它确实是主旨，再查字号、遮挡和分组间距。",
        "PAGES",
    ),
    "fiction": (
        "affect",
        "模型稿出现更多感官和动作词。情绪词差距不清楚。这两项都无法回答动作有没有推动情节。",
        "找出故事中改变下一步选择的一次行动。删掉紧跟的情绪解释，再看读者能否从后果推断动机。",
        "WRITING",
    ),
    "proactive-speaking": (
        "speak_rate",
        "总体接话频率接近，谈及相同词语的接话也接近。换一句提示就可能改变发言率。",
        "找出当时还没解决的具体问题。逐句看插话补充了哪条新信息，以及是否有人已经开始回答。",
        "MEETINGS",
    ),
    "browser-exploration": (
        "drift",
        "在给定步数内，主点击策略较少到达目标，更常离目标变远。能读链接标题的模型缩小了差距。",
        "从第一次走远的页面开始追踪。检查当时是否可见通向目标的链接，以及接下来是否利用新页面排除了错误路线。",
        "BEHAVIOR",
    ),
    "desktop-workflow": (
        "dominant_loop",
        "没有足够证据表明模型更常在两个应用间折返。单看应用名也不知道用户是否正核对另一个文件。",
        "对齐文件名、关闭、保存和编辑的时点。看任务恢复时能否回到仍可编辑的目标文档，并保留此前的改动。",
        "RESUME",
    ),
    "error-recovery": (
        "repaired_fast",
        "抄写出错后，两步内修正的差距不清楚。给到十二步，学习策略仍留下更多错配。",
        "记录首次出错时的目标串和实际串，核对两步与十二步后的剩余差异。区分没有尝试、尝试失败和后来又出错。",
        "ORDER",
    ),
    "game-cooperation": (
        "repeat_block",
        "模型更常在位置和朝向都没变时继续输入同一方向。争道可能加重这种现象，设备记录等待的方式也有影响。",
        "定位两人争同一格的第一步，向后检查各自首次移动的方向、谁让了路和之后是否完成交接。",
        "TEAMS",
    ),
    "game-exploration": (
        "search_step",
        "主策略的重复采样和平均步长都没有清楚差异。另两款指令模型在找峰值时仍频繁回到旧格。",
        "先分清计入的是最高分还是平均分。观察重访前的得分波动、剩余步数和未探索的相邻位置。",
        "ORDER",
    ),
    "interaction-pace": (
        "step_long",
        "模型间隔的相对波动更大，长间隔略多。只有按键时间，分不清犹豫、机器耗时或网络等待。",
        "按动作类型和难度分组，分别记录界面就绪与下一次输入时刻。单列等待界面响应的时间。",
        "CHOICES",
    ),
    "banter": (
        "humor",
        "明确解释笑点的模型稿只有一条。笑声标记也没有清楚差异。现有证据不支持把解释笑点当成通用特征。",
        "指出玩笑借用了对方哪句话。去掉解释性尾句后，请熟悉语境的读者分别评价是否听得懂、是否有趣。",
        "PUNS",
    ),
    "context-recall": (
        "echo",
        "模型更常连用上一轮的原词。只在更早对话里出现的内容词没有明确差异。复述也可能是在确认专名。",
        "保留最后一句，替换前文中的约定或指代对象。看回答是否跟着改变，并核对姓名、数量与时间。",
        "COREFERENCE",
    ),
    "disagreement": (
        "hedge",
        "明确否定或拒绝的措辞较少，不确定措辞较多。听者能否明白对方拒绝了哪项要求还要另查。",
        "让读者只根据答复写下对方是否同意、拒绝了什么、还有什么条件。把不同理解与原请求逐项比对。",
        "INDIRECT",
    ),
    "empathy": (
        "apology",
        "致歉或安慰用语较多，建议先于明确安慰的比例没有上升。词语先后说明不了回应是否贴合处境。",
        "圈出与对方经历直接有关的那一句。再看提出建议前，对方有没有表示需要方案，换一个人的处境还能否原句照用。",
        "SUPPORT",
    ),
    "restraint": (
        "other_speak",
        "模型在出现收尾词或最近一轮提到别人时仍然接话的情形较多。分母是全部机会。收尾词不保证事情已经解决。",
        "核对提问指向谁、问题是否已经处理、这条发言有无新的必要信息。把暂时离开与主动等待分开记录。",
        "MEETINGS",
    ),
    "data-viz": (
        "axis_ellipsis",
        "历史图三张、模型图一张用线或面积连接名义横轴。只有 54 对图，不能据此认定某方更容易误导读者。",
        "先写下希望读者回答的问题，再核对量纲、分母、比例尺和类别顺序。用同一问题比较回答正确率与耗时。",
        "CHART_READERS",
    ),
    "finished-video": (
        "speed_jump",
        "模型重排后，响度和相邻镜头时长的变化较小。更平滑未必更有叙事节奏，也可能削弱刻意的突变。",
        "选一个信息揭晓点，同时检查切镜前后的声音、动作方向和观看时长。确认观众在下一镜出现前看清了关键信息。",
        "CINEMA",
    ),
    "poster": (
        "overprint",
        "同图同字重排后，字迹与背景亮度太接近的部分增加。文字相互叠印的差距不明显。",
        "在预计观看距离检查标题、时间和地点。把文字关掉查看原背景，优先核对笔画正下方明暗接近的区域。",
        "VISUAL",
    ),
    "storyboard": (
        "side_flip",
        "隔一格再现相近构图和重心左右交替都略少。这批重排没有显示模型更爱反复轮换。",
        "按每一镜新增的信息标出转场理由。检查回切是否承担反应、空间交代或视线衔接的作用。",
        "CINEMA",
    ),
    "web-ui": (
        "mobile_outside",
        "新版样式在窄屏上较少横向溢出，段落较少完全移出可视范围。原网页设计年代较早，不能据此评价模板化程度。",
        "在窄屏上只用键盘走一遍主要任务。对照可见标题、焦点顺序和真正能点中的入口。",
        "LINKS",
    ),
    "architecture": (
        "condition",
        "模型稿里含限制、代价或风险词的文本较多，明确条件词却较少。说到风险和写清触发条件是两回事。",
        "任选一项声称的取舍，找到它的适用条件、失败后果和替代方案。回看提案是否真的给了判断所需的数据。",
        "TECHNICAL",
    ),
    "copywriting": (
        "reuse",
        "模型文案跨稿复用短语更多。提到表中没有列出的面料这一项没有明确差异。相似属性也可能导致措辞接近。",
        "删掉属性表原有的词，再换成另一件同类商品。标出仍能原封不动照用的卖点，并向产品资料核对材质和效果。",
        "BRIEFS",
    ),
    "localization": (
        "missing_year",
        "含百分数和年份的原文很少。个别年份没有逐值匹配，不能从这几题推到整体译文质量。",
        "把原文和译文中的数值、单位、日期、否定和条件逐一对齐。另请熟悉当地语境的读者检查称呼与语气。",
        "NEWS_TRANSLATION",
    ),
    "personal-essay": (
        "sense",
        "两边的总结标记都少。模型的感官或动作词更多，词频无法证明亲历，也无法核实一个作者的个人口吻。",
        "挑一个具体物件，追踪它何时出现、主人如何处置、后面产生什么影响。单看末句有没有感悟容易漏掉这些联系。",
        "WRITING",
    ),
    "technical-blog": (
        "condition",
        "代码式标识符的次数没有明确差异，条件词较少。出现代码名并不说明样例能复现。",
        "核对例子所需版本、输入、预期输出和一个失败条件。只在可信的隔离环境中验证有权运行的例子。",
        "TECHNICAL",
    ),
}
NATURAL = {
    "sense",
    "affect",
    "search_step",
    "step_cv",
    "humor",
    "refusal",
    "hedge",
    "apology",
    "audio_step",
    "speed_jump",
    "condition",
    "conclusion",
    "tech_terms",
}


def line(row):
    ratio = row["key"] not in NATURAL

    def fmt(k):
        x = float(row[k])
        return f"{x:.2%}" if ratio else f"{x:.3f}"

    q = float(row["q"])
    return dict(
        key=row["key"],
        name=row["measure"],
        n=int(row["n"]),
        groups=int(row["groups"]),
        human=float(row["human"]),
        machine=float(row["ai"]),
        difference=float(row["diff"]),
        ci=[float(row["lower"]), float(row["upper"])],
        q=q,
        values=f"{fmt('human')} → {fmt('ai')}",
        adjusted="<0.001" if q < 0.001 else f"{q:.3f}",
    )


def assemble():
    with (RESULTS / "outcomes.csv").open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    values = {(v["domain"], v["key"]): v for v in raw}
    if len(values) != len(raw) or len(raw) != 197 or set(NOTES) != set(CORE):
        raise ValueError("Inconsistent outcome family")
    items = {}
    for d, scope in read_scope().items():
        other, finding, review, more = NOTES[d]
        keys = scope["example_key"], other
        data = [line(values[d, k]) for k in keys]
        if keys[0] == keys[1] or not (RELEASE / (more + ".md")).is_file():
            raise ValueError("Missing companion comparison or article")
        if any(not 0 < i["groups"] <= i["n"] <= scope["test"] for i in data):
            raise ValueError("Check item denominators")
        items[d] = dict(
            row=scope["row"],
            label=scope["label"],
            family=scope["family"],
            question=scope["question"],
            comparison=data,
            summary=finding,
            review=review,
            more=more + ".md",
        )
    return items


FOLLOWUPS = {
    9: "[整页布局复核](PLACEMENTS.md)",
    10: "[独立小说和散文](WRITERS.md) · [续写接缝](BOUNDARY.md)",
    11: "[多人聊天](BEHAVIOR.md)",
    12: "[各策略的到达率](results/actions-outcomes.csv)",
    13: "[切换文档前是否保存](BEHAVIOR.md)",
    14: "[抄写错误修复](BEHAVIOR.md)",
    15: "[过滤等待记录](TEAMS.md#把记录条数和覆盖时间分开看)",
    16: "[剩余步数不同的两选游戏](CHOICES.md)",
    17: "[会议插话时机](MEETINGS.md)",
    18: "[整段对话反馈](FED.md)",
    19: "[中文咨询](SERVICE.md)",
    20: "[原对话中的拒绝表达](WRITING.md)",
    21: "[对话整体评价](FED.md)",
    22: "[群聊中的提示变化](BEHAVIOR.md)",
    23: "[图表生成核查](VISUAL.md)",
    24: "[恢复镜头顺序](VISUAL.md)",
    25: "[历史读者对改版的选择](POSTER_PREF.md) · [文字位置](PLACEMENTS.md)",
    26: "[分镜复原](VISUAL.md)",
    27: "[读者的注视位置](GAZE.md)",
    28: "[同题换模型和年代筛选](COMMON.md)",
    29: "[换色和属性检查](CATALOGUE.md) · [跨条件复核](COMMON.md)",
    30: "[数字与单位](ANCHORS.md)",
    31: "[独立散文](WRITERS.md) · [中文观影短评](MOVIE.md) · [英语学习稿误报](LEARNER.md)",
    32: "[补查历史版本](EARLY_LINKS.md) · [重复率与题组权重](COMMON.md)",
}


def render(items):
    with (RESULTS / "period" / "outcomes-archive-plus.csv").open(encoding="utf-8-sig") as f:
        revised = {(r["domain"], r["key"]): r for r in csv.DictReader(f)}
    with (RESULTS / "period" / "outcome-checks.csv").open(encoding="utf-8-sig") as f:
        checked = {(r["domain"], r["key"]): r for r in csv.DictReader(f)}
    if len(checked) != 197 or checked.keys() != revised.keys():
        raise ValueError("Missing historical comparisons")
    doc = [
        "# 原表 24 个问题，各能回答到哪一步",
        "",
        "[领域覆盖与边界](COVERAGE.md) · [全部 197 项比较](results/outcomes.csv) · [逐条结果数据](results/field-guide.json) · [研究报告](REPORT.md)",
        "",
        "读每一项时先看对照中发生了什么，再看手头的作品能否做类似检查。下列复核方法供读者自己核实，不能当作识别作者的规则。"
        "来源判断的效果请另看[独立留出与误报](MODEL.md)。",
        "",
        "每个问题选两项已有比较。第一项沿用覆盖表中的例子，第二项补充另一个角度。选项是在主结果可见后整理的，"
        "没有改变原有的检验或另挑模型。数值按**历史人类 → 主任务模型**排列。各项的分母和分组数单列。"
        "q 是主研究 197 项比较一起校正后的值。q 较大时不能把当前数据当作两边相同的证明，较小时也要看差距是否有实际影响。",
        "",
        "表中“历史版”指补查旧网址后的 archive-plus。“三版”一栏按[年代、分组与多重比较检查](HISTORICAL.md)标记。"
        "通过表示差异较稳，未通过不能推断没有差异。该标记不代表质量好坏或来源识别能力。",
        "",
    ]
    for d, v in items.items():
        doc.extend(
            [
                f"## 第 {v['row']} 行 · {v['label']}",
                "",
                v["question"],
                "",
                f"**{v['summary']}**",
                "",
                "| 对照指标 | 原版人类 → 模型 | 有效对 / 组 | 原版 q | 历史版 q | 三版 |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in v["comparison"]:
            key = (d, r["key"])
            result = "通过" if int(checked[key]["conservative"]) else "未通过"
            updated = line(revised[key])
            doc.append(
                f"| {r['name']} | {r['values']} | {r['n']:,} / {r['groups']:,} | {r['adjusted']} | "
                f"{updated['adjusted']} | {result} |"
            )
        for r in v["comparison"]:
            updated = line(revised[d, r["key"]])
            if updated["n"] != r["n"]:
                note = ""
                if r["q"] < 0.05 <= updated["q"]:
                    note = "收紧年代筛选后，差异未达到原有的多重比较标准。"
                doc.extend(
                    [
                        "",
                        f"历史版“{r['name']}”保留 {updated['n']:,} 对、{updated['groups']:,} 组，"
                        f"人类 → 模型为 {updated['values']}。{note}",
                    ]
                )
        extra = FOLLOWUPS.get(v["row"])
        doc.extend(
            [
                "",
                f"**拿到一份作品时**　{v['review']}",
                "",
                f"[相关实验]({v['more']}) · [逐项测量](data/schema/{d}.json)" + (f" · {extra}" if extra else ""),
                "",
            ]
        )
    return "\n".join(doc)


def publish(verify=False):
    items = assemble()
    raw = json.dumps(items, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    for dest, value in ((DATA, raw), (DOCUMENT, render(items))):
        if verify:
            if dest.read_text(encoding="utf-8") != value:
                raise ValueError("Stale field guide")
        else:
            dest.write_text(value, encoding="utf-8", newline="\n")


@lru_cache(maxsize=1)
def guide():
    return load_json(DATA)


if __name__ == "__main__":
    publish()
