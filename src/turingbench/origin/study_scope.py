"""Crosswalk the original workbook rows with measured constructs and their limits."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .catalog import CORE, RESULTS, domain_table, schema
from .common import RELEASE, ROOT

# Key denotes a directly inspectable row in outcomes.csv. It is a locator,
# never a primary endpoint selected for the direction of its effect.
SCOPE = {
    "slide-aesthetics": (
        "overprint",
        "同页重排文字，检查叠印、低亮度差和出界。另测历史会议稿。",
        "信息的先后层级、留白是否合理和整场讲解效果需要读者评审。",
    ),
    "fiction": (
        "sense",
        "同上文续写，统计动作与感官词、直接情绪词和跨题措辞复用。另查历史读者评分。",
        "词频不表示动作改变了情节，也不能衡量留白效果。",
    ),
    "proactive-speaking": (
        "topic_speak",
        "在未被点名的群聊机会中，比较接话频率以及与话题的文字重合。",
        "看不到候选人的实时状态，未记录发言是否帮到了提问者。",
    ),
    "browser-exploration": (
        "arrival",
        "从同一起点找目标页面，检查抵达、绕行和回访。追加语言模型选路。",
        "固定链接图不含搜索框、多标签、网页可信度判断和真实购买决策。",
    ),
    "desktop-workflow": (
        "lag2",
        "复现前台应用切换。另查保存机会与 15,095 次跨文档编辑的去向。",
        "缺少文件内容、操作者意图和丢失记录，回切应用也可能是主动核对。",
    ),
    "error-recovery": (
        "unfixed",
        "从抄写首次出错开始，统计退格、再次出错及十二步后仍有错配的窗口。",
        "不覆盖软件报错、跨步骤回滚和非文字操作。预测下一键与实际修复分开。",
    ),
    "game-cooperation": (
        "blocked_near",
        "同局看阻挡、等待与搭档历史，追踪争道后的动作、物品交接和整队交付。",
        "不能从方向输入读出队友的计划、最佳分工或整队胜负的原因。",
    ),
    "game-exploration": (
        "search_repeat",
        "固定网格与起点，核对重复采样、跳跃、奖励和选择方式改变后的行为。",
        "复查可能有利于降低噪声。探索目标限于带噪收益图。",
    ),
    "interaction-pace": (
        "step_cv",
        "控制按键类型，对比快慢、长间隔和前后相关，追加下一间隔的条件预测。",
        "没有独立操纵任务难度或网络延迟，无法分出主动等待与被动耗时。",
    ),
    "banter": (
        "explain_joke",
        "检查讽刺或闲聊的接话与解释笑点。另重算同题双关语的历史读者评分。",
        "双关语评分限于旧英文系统，未请听众评价当下对话的趣味、分寸和时机。",
    ),
    "context-recall": (
        "older_overlap",
        "比较早期内容词再现、近轮复述和话题匹配。另查资料卡与指代选择。",
        "不能仅靠词语相同判断是否理解指代、兑现旧约定或抓住隐含需求。",
    ),
    "disagreement": (
        "refusal",
        "比较否定、保留态度、反对和道歉措辞，另查英语读者怎样解读间接回答。",
        "读者在推测提问者的理解，发言者的实际意图和关系变化仍未知。",
    ),
    "empathy": (
        "advice_first",
        "检查安慰与建议的措辞、位置和套语。另与历史对话的策略记录、反馈核对。",
        "词表会漏掉很多建议。倾诉者只给当时的人类回复评分，没有评价本次模型回答。",
    ),
    "restraint": (
        "close_speak",
        "按收尾、点到他人和近期活跃等机会，检查是否接下一轮和连续未接话次数。",
        "收尾词不保证问题已解决，发言空白也不代表主动克制。",
    ),
    "data-viz": (
        "nominal_path",
        "核对名义变量连线、截断和数轴设置。另对照历史读者在推荐设计上的准确率和用时。",
        "读者实验只覆盖特定任务和备选形式，不能判断误导意图或整版叙事效果。",
    ),
    "finished-video": (
        "audio_step",
        "重排同一批片段，对比转场响度、镜头时长、构图和排序恢复。另查影片切镜时长。",
        "没有独立制作整部影片，未测观众对叙事、对白和配乐的理解。",
    ),
    "poster": (
        "weak_ink",
        "同图同字重排，检查背景亮度差、覆盖和出界。另查历史读者对自动改版的选择。",
        "主任务固定字体、颜色和字号。另批历史读者没有评价本次模型排版。",
    ),
    "storyboard": (
        "return_rate",
        "按关键帧重排，检查回切、构图变化和顺序复原。另查电影中连续景别是否反复轮换。",
        "可能有多种合理顺序，未评估从剧本创作镜头的能力。",
    ),
    "web-ui": (
        "mobile_scroll",
        "对固定页面更换样式，检查窄屏溢出、入口位置、小字、Tab 焦点与链接命中。另用历史眼动检查落点预测。",
        "眼动来自另一批原始网页。没有让读者实际试用、点击或评价本次改版。",
    ),
    "architecture": (
        "limits",
        "续写技术提案，比较条件、代价和内容匹配。查原提案其他段落能否印证新术语。",
        "出现限制词不代表识别了真正约束，需另查技术决策和故障场景。",
    ),
    "copywriting": (
        "unstated_fabric",
        "依据服装属性写中文文案，检查属性覆盖、未给出的材质词、泛化赞美和套语。",
        "资料可能省略真实属性，没有对目标受众、转化或主观说服力做试验。",
    ),
    "localization": (
        "missing_percent",
        "英译中核对百分数、年份和其他信息锚点，另查历史翻译专家标注。",
        "数字可有等价写法。新增译文的语气、中文地道程度和礼貌仍需双语评审。",
    ),
    "personal-essay": (
        "conclusion",
        "同上文续写随笔，统计第一人称、感官与动作、总结标记和跨题复用。",
        "未核实作者亲历和个人记忆，也不把少量总结标记当成写作缺陷。",
    ),
    "technical-blog": (
        "tech_terms",
        "比较代码式标识符、条件、例证词、风险表述和复用。另查原文能否印证新术语。",
        "没有对每篇的技术事实、示例可运行性或读者学习效果逐项评分。",
    ),
}
GROUPS = {
    "behavior": ("操作行为", "BEHAVIOR"),
    "writing": ("深度文字", "WRITING"),
    "social": ("社交互动", "WRITING"),
    "visual": ("视觉产物", "VISUAL"),
}


def workbook_rows(book: Path):
    """Read the original inventory only. Ignore formulas, macros and external references."""
    with ZipFile(book) as z:
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        if len(sheets) != 1 or sheets[0].get("name") != "领域清单":
            raise ValueError("Unexpected workbook")
        strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for c in sheet.findall(".//{*}c"):
        v = c.findtext("{*}v", default="")
        cells[c.get("r")] = strings[int(v)] if c.get("t") == "s" else v
    if [cells[col + "8"] for col in "BCDE"] != ["问题 ID", "大领域", "问题类型", "一句话描述"]:
        raise ValueError("Workbook columns changed")
    for row in range(9, 33):
        yield row, *(cells[col + str(row)] for col in "BCDE")


def read_scope():
    labels = domain_table()
    with (ROOT / "01_domains/domains.csv").open(encoding="utf-8-sig", newline="") as f:
        expected = {r["领域ID"]: r["一句话描述"] for r in csv.DictReader(f)}
    with (RESULTS / "outcomes.csv").open(encoding="utf-8-sig", newline="") as f:
        outcomes = {(r["domain"], r["key"]): r for r in csv.DictReader(f)}
    data = {}
    for row, d, family, label, description in workbook_rows(ROOT / "01_domains/domains.xlsx"):
        group, page = GROUPS[labels[d]["family"]]
        if (family, label, description) != (group, labels[d]["label"], expected[d]) or d in data:
            raise ValueError(f"Workbook and study disagree in row {row}")
        if d in {"proactive-speaking", "restraint"}:
            page = "BEHAVIOR"
        key, measured, boundary = SCOPE[d]
        r = outcomes[d, key]
        s = schema(d)
        if r["label"] != label or r["split"] != "test" or int(r["n"]) <= 0:
            raise ValueError("No measured test outcome")
        data[d] = dict(
            row=row,
            domain=d,
            family=family,
            label=label,
            question=description,
            measured=measured,
            limit=boundary,
            pairs=sum(s["counts"].values()),
            test=s["counts"]["test"],
            groups=s["groups"]["test"],
            example_key=key,
            measure=r["measure"],
            example_n=int(r["n"]),
            example_groups=int(r["groups"]),
            topic=page + ".md",
        )
    if set(data) != set(CORE) or set(data) != set(SCOPE) or len(data) != 24:
        raise ValueError("Missing or duplicate domains")
    return data


def render(data):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(next(iter(data.values()))), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data.values())
    rows = [
        "# 逐行核对用户领域表",
        "",
        "[领域清单的 B8 至 E32](../../01_domains/domains.xlsx)给出问题。本页按原始行序列出 24 域的实际任务与尚需补证的环节。"
        "测试对和组数按域的主测试计算。点击领域查阅专题，点击数字查看测量字典。"
        "[对照表下载](results/coverage.csv)另含一个可在[完整结果](results/outcomes.csv)按领域与指标键查到的例子，"
        "其有效分母可能小于全域测试量。例子只作索引。详见[逐域回答与复核建议](FINDINGS.md)和[研究报告](REPORT.md)。",
        "",
        "第 11、17、22 行另查[四人会议中的发言时机](MEETINGS.md)。"
        "第 13 行另有[最近文档与关闭状态的推荐比较](RESUME.md)。第 16、17 行另有[探索与反应时的历史实验](CHOICES.md)，"
        "对照不同剩余步数下可以获得的信息。第 19 行另有[同句不同指代](COREFERENCE.md)。补充材料不累加进下表的主测试分母。",
        "",
        "| 行 | 领域和原问题 | 测试对 / 组 | 本次实测 | 解释边界 |",
        "|---:|---|---:|---|---|",
    ]
    for d, t in data.items():
        rows.append(
            f"| {t['row']} | [{t['label']}]({t['topic']})<br>{t['question']} "
            f"| [{t['test']:,} / {t['groups']:,}](data/schema/{d}.json) | {t['measured']} | {t['limit']} |"
        )
    return "\n".join(rows) + "\n", out.getvalue()


def publish(verify=False):
    md, csv_data = render(read_scope())
    for path, text in [(RELEASE / "COVERAGE.md", md), (RESULTS / "coverage.csv", csv_data)]:
        if verify:
            if path.read_text(encoding="utf-8-sig") != text:
                raise ValueError("Out-of-date scope file")
        else:
            path.write_text(text, encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8", newline="\n")


if __name__ == "__main__":
    publish()
