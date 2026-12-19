# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools==4.60.1", "reportlab==4.4.9"]
# ///
"""Typeset the Chinese research digest from the frozen tables. Optional reportlab dependency."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import getFont, registerFont, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = A4
L = 42
R = W - L
S = R - L
BODY = "Sans400"
BOLD = "Sans700"
SONG = "Serif700"
PAPER = "#fcfbf6"
INK = "#142f2d"
SUB = "#3b5754"
MUTED = "#526d68"
DEEP = "#0c3c37"
ACCENT = "#006e60"
JADE = "#78d2ae"
SALMON = "#fa9c72"
RUST = "#aa3c1c"
MIST = "#e6f1ea"
CREAM = "#f4efe4"
LINE = "#c3d2c9"
WHITE = "#ffffff"
URL = "https://github.com/Prism-Shadow/TuringBench/"
BRANCH = "work/three-stage-pipeline"
N_PAGES = 21

# The selected task checks match the examples in REPORT.md. No inference data are fit here.
FAMILIES = [
    (
        "操作行为",
        "在有限步数内找目标、改正错配",
        "在相同的操作窗口里，哪些策略更容易卡住？",
        "路径和时长都受到任务设置约束。按键或动作相似，不能推断操作者的真实目的。",
        [
            (
                "browser-exploration",
                "arrival",
                "12 步内抵达目标",
                "百科链接图里的局部选路策略常在步数用完前仍没到达目标。",
                "%",
            ),
            (
                "desktop-workflow",
                "lag2",
                "隔一步回到同一应用",
                "只有 8 个测试用户组。重新切回应用，也可能是在核对资料。",
                "%",
            ),
            (
                "error-recovery",
                "unfixed",
                "窗口末仍有错配",
                "从抄写首次出错起再看 12 步。两边都有没解决的错配。",
                "%",
            ),
            (
                "game-cooperation",
                "repeat_block",
                "受阻后重复同向输入",
                "两人合作任务中，位置未变又重复按同一方向。采样节奏也会影响计数。",
                "%",
            ),
            (
                "game-exploration",
                "search_repeat",
                "重访已探索过的格点",
                "收益观测有噪声，回访可能有价值。区间允许正反两种结果。",
                "%",
            ),
            (
                "interaction-pace",
                "step_cv",
                "键间隔变异系数",
                "键入节奏波动更大。该测量不能区分主动停顿和系统延迟。",
                "",
            ),
        ],
        "学习策略和语言模型分开看",
        "这里的选路和修复模型从训练轨迹学习。换为可读标题或键入历史的语言模型后，候选项与提示也会影响表现。不要把这两类系统合并成一个失败率。",
        "BEHAVIOR",
    ),
    (
        "社交互动",
        "什么时候接话，什么时候应当停下",
        "接话的频率可以复核，分寸还需要回到对话里看。",
        "发言人不一定在线，上一句的点名也未必是排他的邀请。下列差异没有测量当事人的感受。",
        [
            (
                "banter",
                "explain_joke",
                "直说笑点或玩笑",
                "这一规则只命中了 1 条模型回复，无法凭它判断幽默感。",
                "%",
            ),
            (
                "context-recall",
                "echo",
                "复用上一轮的四个字词",
                "确认数字或专名时也会重复，复述不能单独证明模型忘了早先内容。",
                "%",
            ),
            (
                "disagreement",
                "refusal",
                "否定或拒绝用语 / 百单元",
                "这类措辞较少。能否把不同意见说清楚，需要看具体上下文。",
                "",
            ),
            (
                "empathy",
                "advice_first",
                "建议先于确认或无确认",
                "建议词未见提前。另查英语对话，词表只找到约三分之一的自报建议。",
                "%",
            ),
            (
                "proactive-speaking",
                "offtopic_speak",
                "无长词重合仍接话",
                "两个均值十分接近。词面有没有重合没有告诉我们插话能否帮到人。",
                "%",
            ),
            (
                "restraint",
                "other_speak",
                "点名他人时仍接话",
                "按各窗口的全部机会计算联合发生率。被点到的人也可能期待别人回答。",
                "%",
            ),
        ],
        "把机器能读到的条件写清楚",
        "接话研究只看历史群聊中下一条消息的机会。最近几轮的发言、话题和收尾词可见，参与者未写出的需要与候选人的实时状态不可见。",
        "BEHAVIOR",
    ),
    (
        "视觉产物",
        "同一份图文，换个位置会怎样",
        "海报重排后，字迹和背景更容易混在一起。",
        "在版面任务中固定底图、文字和字号，在剪辑任务中固定素材。结果仅说明这些条件下的变化。",
        [
            (
                "data-viz",
                "nominal_path",
                "用线连接名义类别轴",
                "历史图 3 张、模型图 1 张。这个样本不足以判定哪方的图更易懂。",
                "%",
            ),
            (
                "finished-video",
                "audio_step",
                "转场音量差 / 分贝",
                "音量变化更平缓。突变和平滑都可能是有意的剪辑安排。",
                "",
            ),
            (
                "poster",
                "weak_ink",
                "字迹与背景亮度过近",
                "低亮度差字迹占比上升，可能影响阅读。没有实测观众的辨认速度。",
                "%",
            ),
            (
                "slide-aesthetics",
                "weak_ink",
                "字迹与背景亮度过近",
                "幻灯片的区间跨过零，单页结果不能代表整场讲解的质量。",
                "%",
            ),
            (
                "storyboard",
                "return_rate",
                "隔一格构图更相似",
                "这类回切结构略少。排序任务没有评判故事是否完整。",
                "%",
            ),
            (
                "web-ui",
                "mobile_scroll",
                "手机页面超宽比例",
                "新 CSS 在手机宽度下溢出更少。旧网页所处的设备年代也很重要。",
                "%",
            ),
        ],
        "另一批真实会议页面提供了复查",
        "用 717 张幻灯片和 235 张海报检查文字碰撞。离线报告提供 952 对线框，读者可以逐页对照，同时核对字体和几何边界对测量的影响。",
        "VISUAL",
    ),
    (
        "深度文字",
        "跨稿复用与单篇重复有何不同",
        "同一种商品套话可以写进很多篇各不重复的文案。",
        "词频按每百单元计算时，汉字按字，英文按词，数字串按一个单元。写作质量仍需结合用途判断。",
        [
            (
                "architecture",
                "condition",
                "条件词 / 百单元",
                "条件词更少，但写到限制或代价的指标呈现另一种方向。",
                "",
            ),
            (
                "copywriting",
                "reuse",
                "训练库短语重合",
                "常用商品属性、分词和占位符都能抬高重合。另用留出商品建库复查。",
                "%",
            ),
            (
                "fiction",
                "sense",
                "感官或动作词 / 百单元",
                "模型稿反而用了更多动作和感官词。词多不能保证能推动情节。",
                "",
            ),
            (
                "localization",
                "missing_year",
                "年份未逐值匹配",
                "已修正逗号后数字漏读。623 题仅 48 题有可识别年份，改用文字也可能漏计。",
                "%",
            ),
            (
                "personal-essay",
                "conclusion",
                "总结标记 / 百单元",
                "两类作品中的标记都很少，缺乏证据支持模型经常在段末总结。",
                "",
            ),
            (
                "technical-blog",
                "specific",
                "举例标记 / 百单元",
                "两边接近，命中词表和提供实际有用的示例是两件事。",
                "",
            ),
        ],
        "在另一种短语库中核对",
        "扣掉商品题面已有的字串，分开建库和测试后，四组模型文案仍然更常复用其他商品稿的短语。科技博客单篇内的重复却更少，不能用一个“重复率”概括。",
        "WRITING",
    ),
    (
        "扩展领域",
        "从微型图像到可运行程序",
        "缩放图像或换一套语音档案，原来的判别经验可能失效。",
        "扩展六域共 82,991 对。每个领域的单位不同，样本多的领域并不自动拥有更强的年代证据。",
        [
            ("photo-32", "freq_hi", "高频能量占比", "32 像素图上的差异方向与下方的普通图像相反。", "%"),
            ("photo", "freq_hi", "高频能量占比", "缩放、压缩和合成方式均能改变这个比例。", "%"),
            (
                "speech",
                "silent",
                "低音量短帧",
                "比峰值低 40 分贝的短帧更少。原测试未逐句匹配，见第 12 页。",
                "%",
            ),
            (
                "python",
                "failed",
                "未通过运行检验",
                "包括资源与依赖等原因。人类参考解已经过筛选，原测试也可能有遗漏。",
                "%",
            ),
            (
                "abstract",
                "recurrence",
                "篇内短语重复",
                "在这一批较早模型的摘要里，一篇文章内部复用短语更常见。",
                "%",
            ),
            (
                "open-qa",
                "generic",
                "通用评价短语 / 百单元",
                "两边回答的长短和写作习惯，都可能影响常用评价措辞出现的频率。",
                "",
            ),
        ],
        "外部任务揭示的另一个限制",
        "人类和机器都可能写出完全相同的短答案。若只把这份答案交给判别器，它的来源没有可供区分的信息。查到版本、题目和出处会更有帮助。",
        "COLLISIONS",
    ),
]


def github(path):
    if path == "/":
        return URL + "tree/" + BRANCH
    if path.startswith("https://"):
        return path
    if path.startswith("@"):
        return URL + "blob/" + BRANCH + "/" + path[1:]
    mode = "tree/" if path.endswith("/") else "blob/"
    return URL + mode + BRANCH + "/research/origin24/" + path


def data(root):
    def rows(name):
        with (root / "results" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    scores = {
        v["domain"]: v
        for v in rows("scores")
        if (v["split"], v["kind"], v["engine"]) == ("test", "main", "lora")
    }
    outcome = {(v["domain"], v["key"]): v for v in rows("outcomes")}
    scope = {v["domain"]: v for v in rows("coverage")}
    if len(outcome) != 197 or sum(float(v["q"]) < 0.05 for v in outcome.values()) != 120:
        raise ValueError("Refresh the report for the new primary comparisons")
    if len(scores) != 30 or len(scope) != 24 or sum(int(v["test"]) for v in scope.values()) != 12097:
        raise ValueError("New domain counts")
    if sum(int(v["real"]) for v in scores.values()) != 29596:
        raise ValueError("Unexpected test set")
    if set(scores) != {v[0] for f in FAMILIES for v in f[4]}:
        raise ValueError("Missing measured domain")
    return scope, scores, outcome


class Digest:
    def __init__(self, root, fonts, destination):
        for name in (BODY, BOLD, SONG):
            registerFont(TTFont(name, str(fonts / (name + ".ttf"))))
        self.scope, self.scores, self.outcomes = data(root)
        self.root = root
        self.c = canvas.Canvas(str(destination), pagesize=A4, pageCompression=1, invariant=1, lang="zh-CN")
        self.c.setTitle("人类与模型作品对照研究 | Origin24")
        self.c.setAuthor("TuringBench / Origin24")
        self.c.setSubject("30 个领域的任务差异、来源证据与误报风险")
        self.c.setCreator("TuringBench")
        self.page = 0
        self.links = []
        self.line_boxes = []
        self.widths = {f: getFont(f).face.charWidths for f in (BODY, BOLD, SONG)}

    def json(self, path):
        return json.loads((self.root / path).read_text(encoding="utf-8"))

    def start(self, title, tag, chapter, subtitle):
        self.page += 1
        self.c.bookmarkPage(f"p{self.page}")
        self.c.addOutlineEntry("  ".join((tag, title)), f"p{self.page}", 0)
        self.box(0, 0, W, H, PAPER)
        self.mark()
        self.text(L + 25, 37, "TuringBench", 11, DEEP, BOLD)
        self.text(L + 106, 37, "/   ORIGIN24", 8.3, MUTED, BOLD)
        self.text(R, 37, tag + "     /     " + chapter, 8.9, SUB, BOLD, "right")
        self.rule(51)
        self.text(L, 93, title, 23.5, DEEP, SONG, maxw=S)
        self.text(L, 119, subtitle, 11.5, ACCENT, BOLD, maxw=S)

    def mark(self):
        self.box(L, 23, 18, 18, DEEP)
        self.box(L + 3.4, 27.3, 11.2, 1.7, WHITE)
        self.box(L + 8.1, 28.5, 1.8, 8.4, WHITE)
        self.dot(L + 13, 35.3, 1.5, SALMON)

    def end(self, references):
        self.rule(773)
        x = L
        for label, path in references:
            x = self.link(x, 791, label, path, 8.0) + 17
        if x - 17 > R:
            raise ValueError(("References overlap", self.page, x))
        self.text(L, 818, "2026 年 12 月 18 日    /    Prism-Shadow · TuringBench", 8.2, MUTED)
        self.text(R, 818, f"{self.page:02d}    /    {N_PAGES:02d}", 8.6, DEEP, BOLD, "right")
        self.c.showPage()

    def box(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, a, b, c, d, col=LINE, width=0.7):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(a, H - b, c, H - d)

    def rule(self, y, x=L, right=R, col=LINE, width=0.6):
        self.line(x, y, right, y, col, width)

    def dot(self, x, y, r, color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, H - y, r, stroke=0, fill=1)

    @staticmethod
    def width(s, size, font=BODY):
        return stringWidth(str(s), font, size)

    def text(self, x, y, s, size=10, color=INK, font=BODY, align="left", maxw=None):
        t = str(s)
        missing = set(c for c in t if ord(c) not in self.widths[font])
        if missing:
            raise ValueError((self.page, "glyphs", missing, font))
        w = self.width(t, size, font)
        if maxw is not None and w > maxw + 0.2:
            raise ValueError((self.page, round(y), round(w, 1), round(maxw, 1), t))
        x0 = x - (w if align == "right" else w * 0.5 if align == "center" else 0)
        if x0 < 0 or x0 + w > W or y > H:
            raise ValueError(("Outside paper", self.page, x0, y, t))
        # Guard against accidental overlaps in adjacent columns and lines.
        for page, old_x, old_y, old_w, old_size, old_text in reversed(self.line_boxes):
            if page != self.page:
                break
            if (
                min(old_x + old_w, x0 + w) - max(old_x, x0) > 0.2
                and min(old_y, y) - max(old_y - old_size * 0.75, y - size * 0.75) > 0.2
            ):
                raise ValueError((self.page, "overlapping text", old_text, t))
        self.line_boxes.append((self.page, x0, y, w, size, t))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x0, H - y, t)
        return x0 + w

    def para(self, x, y, t, w, size=10.25, leading=17, color=INK, font=BODY, lines=5):
        words = []
        for unit in re.findall(r"-16 % 10|[a-zA-Z0-9./_%+,-]+|.", t):
            if words and (unit in "，、。）》：%”」；！？" or words[-1][-1] in "（《“「"):
                words[-1] += unit
            else:
                words.append(unit)
        all_lines = []
        line = ""
        for piece in words:
            if not line:
                line = piece.lstrip()
            elif self.width(line + piece, size, font) <= w:
                line += piece
            else:
                all_lines.append(line.rstrip())
                line = piece.lstrip()
        if line:
            all_lines.append(line.rstrip())
        if len(all_lines) > lines:
            raise ValueError(("Too many lines", self.page, y, len(all_lines), lines, t))
        for i, z in enumerate(all_lines):
            self.text(x, y + i * leading, z, size, color, font, maxw=w)
        return y + (len(all_lines) - 1) * leading

    def link(self, x, y, label, path, size=8.2):
        end = self.text(x, y, label, size, ACCENT, BOLD)
        self.line(x, y + 2.5, end, y + 2.5, "#79ad9b", 0.55)
        self.c.linkURL(github(path), (x, H - y - 4, end, H - y + size + 2), relative=0, thickness=0)
        self.links.append(path)
        return end

    def section(self, y, title, note=None):
        self.box(L, y - 11.6, 3.3, 13.5, ACCENT)
        self.text(L + 11, y, title, 13.3, DEEP, BOLD)
        if note:
            self.text(R, y, note, 8.2, MUTED, BODY, "right", S - 240)

    def panel(self, top, title, description, height=81):
        self.box(L, top, S, height, MIST)
        self.text(L + 14, top + 22, title, 12.4, DEEP, BOLD, maxw=S - 28)
        self.para(L + 14, top + 42, description, S - 28, 9.95, 16, SUB, lines=3 if height >= 88 else 2)

    def table(self, top, headers, rows, widths, align=None, row_h=27, size=9.7, head=9):
        ratio = S / sum(widths)
        widths = [v * ratio for v in widths]
        align = align or ["left"] + ["right"] * (len(widths) - 1)
        self.box(L, top, S, 25, DEEP)

        def cells(y, row, header):
            x = L
            for i, (val, w, pos) in enumerate(zip(row, widths, align, strict=True)):
                a = x + w - 8 if pos == "right" else x + w / 2 if pos == "center" else x + 8
                self.text(
                    a,
                    y,
                    val,
                    head if header else size,
                    WHITE if header else INK,
                    BOLD if header or i == 0 else BODY,
                    pos,
                    w - 15.5,
                )
                x += w

        cells(top + 16.4, headers, True)
        y = top + 25
        for i, values in enumerate(rows):
            if i % 2 == 0:
                self.box(L, y, S, row_h, "#edf2ec")
            cells(y + row_h * 0.5 + size * 0.33, values, False)
            y += row_h
        self.rule(y)
        return y

    def pair_bars(self, top, rows, label_width=122, w=310, maximum=1):
        for i, (name, a, b) in enumerate(rows):
            y = top + 32 * i
            x = L + label_width
            self.text(L, y + 14, name, 9.7, DEEP, BOLD, maxw=label_width - 5)
            for j, (v, col) in enumerate(((a, ACCENT), (b, RUST))):
                self.box(x, y + 2 + 9 * j, w, 5.8, "#e6e9e3")
                self.box(x, y + 2 + 9 * j, w * v / maximum, 5.8, col)
                self.text(R, y + 8 + 10 * j, f"{v:.2%}", 8.25, col, BOLD, "right", R - x - w - 4)
        return top + len(rows) * 32

    def domains(self, index):
        category, title, subtitle, description, rows, topic, takeaway, doc = FAMILIES[index]
        self.start(title, f"{self.page + 1:02}", category, subtitle)
        self.para(L, 142, description, S, 9.8, 15, MUTED, lines=1)
        self.rule(158)
        self.text(L, 176, "任务差异   /   人类与模型的有效对照", 9.2, ACCENT, BOLD)
        self.text(R, 176, "跨域微调来源识别", 9.2, ACCENT, BOLD, "right")
        self.rule(187, col=ACCENT, width=0.9)
        for j, (d, key, name, note, unit) in enumerate(rows):
            r = self.outcomes[d, key]
            p = self.scores[d]
            line = 187 + 74 * j
            score = float(p["auc"])
            h = float(r["human"])
            m = float(r["ai"])
            label = r["label"]
            if d in self.scope:
                label = self.scope[d]["label"]
            self.text(L, line + 18.5, label, 11.35, DEEP, BOLD, maxw=106)
            self.text(L + 110, line + 18.5, name, 9.9, INK, BOLD, maxw=153)
            n, g = int(r["n"]), int(r["groups"])
            self.text(L + 372, line + 18.5, f"{n:,} 对 / {g:,} 组", 8.7, SUB, BODY, "right", 106)

            def value(x):
                return f"{x:.2%}" if unit else f"{x:.3f}"

            q = float(r["q"])
            qtxt = "q < 0.001" if q < 0.001 else f"q = {q:.3f}"

            def diff(x):
                v = float(r[x])
                return f"{v * 100:+.2f}" if unit else f"{v:+.3f}"

            self.text(L, line + 39, "人类 " + value(h), 9.6, ACCENT, BOLD, maxw=76)
            self.text(L + 80, line + 39, "模型 " + value(m), 9.6, RUST, BOLD, maxw=77)
            self.text(
                L + 162,
                line + 39,
                "差 " + diff("diff") + "  [" + diff("lower") + ", " + diff("upper") + "]",
                9.4,
                INK,
                maxw=158,
            )
            self.text(L + 372, line + 39, qtxt, 8.75, MUTED, BODY, "right", 52)
            self.text(L, line + 58, note, 9.0, SUB, maxw=374)
            self.line(L + 384, line + 10, L + 384, line + 63)
            x = L + 400
            w = R - x
            self.text(x, line + 19, f"AUC  {score:.3f}", 10.1, INK, BOLD)
            self.line(x, line + 34, R, line + 34, LINE, 1.9)
            self.line(x + 0.5 * w, line + 29, x + 0.5 * w, line + 39, MUTED, 0.55)
            self.line(x + w * float(p["auc_l"]), line + 34, x + w * float(p["auc_u"]), line + 34, ACCENT, 2)
            self.dot(x + w * score, line + 34, 3.3, ACCENT)
            self.text(x, line + 56, "判定比例  " + format(float(p["coverage"]), ".1%"), 9, SUB)
            self.rule(line + 74)
        self.para(
            L,
            647,
            "差为模型减人类，百分比之差用百分点。方括号为 95% 分组区间，q 为多重校正后的值。右图横轴从 0 到 1，中点 0.5，线段为来源 AUC 的 95% 区间。左右两侧可能有不同的有效样本数。",
            S,
            8.55,
            13.5,
            MUTED,
            lines=2,
        )
        self.panel(677, topic, takeaway, 78)
        refs = [
            ("任务专题", doc + ".md"),
            ("全部 197 项", "results/outcomes.csv"),
            ("来源表现", "results/scores.csv"),
        ]
        if index == 1:
            refs.append(("对话与写作", "WRITING.md"))
        if index == 2:
            refs.append(("会议版面", "PAGES.md"))
        if index == 3:
            refs.append(("跨模型复核", "CONSISTENCY.md"))
            refs.append(("翻译勘误", "ANCHORS.md"))
        if index == 4:
            refs.append(("编程", "PROGRAMMING.md"))
        if index < 4:
            refs.append(("原表对应", "COVERAGE.md"))
        self.end(refs)

    def front(self):
        self.page = 1
        self.c.bookmarkPage("p1")
        self.c.addOutlineEntry("01  主要发现", "p1", 0)
        self.box(0, 0, W, H, PAPER)
        self.box(0, 0, W, 309, DEEP)
        self.box(L, 29, 20, 20, WHITE)
        self.box(L + 4, 33, 12, 2, DEEP)
        self.box(L + 8.8, 34, 2, 11, DEEP)
        self.dot(L + 15, 42, 1.8, RUST)
        self.text(L + 28, 44, "TuringBench", 12, WHITE, BOLD)
        self.text(R, 44, "ORIGIN24     /     研究摘要     /     2026.12", 9, JADE, BOLD, "right")
        self.line(L, 65, R, 65, "#47766d")
        self.text(L, 102, "以 2022 年前的人类作品为对照", 13, JADE, BOLD)
        self.text(L, 158, "一份作品的来源，", 33.7, WHITE, SONG)
        self.text(L, 205, "有哪些证据可查？", 33.7, WHITE, SONG)
        self.para(
            L,
            254,
            "在相近的任务中比较人类和模型，再用单份作品判断来源。能区分来源的特征，有多少能指出真正影响使用的问题？",
            S,
            12,
            20,
            "#e3f0e7",
            lines=2,
        )
        for i, (num, text) in enumerate(
            [
                ("162,252", "配对，含六个扩展领域"),
                ("30", "领域，含原表全部 24 项"),
                ("29,596", "留出测试配对"),
            ]
        ):
            x = (L, L + 193, L + 373)[i]
            self.text(x, 360, num, 24, DEEP, SONG)
            self.text(x, 383, text, 9.4, MUTED)
        self.rule(405)
        self.section(442, "三件值得核实的事")
        for i, (topic, copy, page) in enumerate(
            [
                (
                    "明确的任务条件能揭示失败",
                    "资料不含答案时，三款模型有 25.5% 至 47.0% 的回答未按要求弃答。格式偏差也计入其中，无法全部归为编造。",
                    "08",
                ),
                (
                    "常说的风格特征在不同任务里可能反过来",
                    "四组模型都更常跨商品复用文案短语，但在单篇科技博客里反而较少重复。把它们合并成一种普遍风格会丢失关键信息。",
                    "06",
                ),
                (
                    "来源分数会受采集和处理方式影响",
                    "24 个指定领域的跨域模型平均 AUC 为 0.7894，平均判定比例为 39.97%。在另一套朗读档案中，统一时长和音量等处理后，真人误报率达 56.81%。",
                    "12",
                ),
            ]
        ):
            y = 482 + i * 77.5
            self.text(L, y, f"0{i + 1}", 10.5, ACCENT, BOLD)
            self.text(L + 32, y, topic, 12.2, INK, BOLD)
            self.text(R, y, "见第 " + page + " 页", 8.6, MUTED, BODY, "right")
            self.c.linkRect(
                "", "p" + str(int(page)), (R - 50, H - y - 2, R, H - y + 12), relative=0, thickness=0
            )
            self.para(L + 32, y + 19, copy, S - 32, 10.15, 15.8, SUB, lines=2)
        self.box(L, 706, S, 47, MIST)
        self.text(L + 12, 725, "使用边界", 10.1, DEEP, BOLD)
        self.text(L + 82, 725, "分数依赖领域、参考样本和假设的模型占比。", 9.95, DEEP)
        self.text(L + 82, 742, "单份材料的判读无法证明作者身份、违规或机器写作比例。", 9.95, DEEP)
        self.end(
            [
                ("分支首页", "/"),
                ("研究报告", "REPORT.md"),
                ("逐题结论", "FINDINGS.md"),
                ("领域对应表", "COVERAGE.md"),
                ("模型卡", "MODEL.md"),
                ("复算说明", "REPRODUCE.md"),
            ]
        )

    def design(self):
        self.start("配对、年代与不确定性", "02", "研究设计", "历史作品的时间证据与任务匹配分别核对。")
        self.para(
            L,
            149,
            "一对数据含一份历史对照和一份模型产物。文字通常共享题面或上下文，版面任务固定图文，活动任务固定可见前史。部分图片与录音只能匹配来源类别或时长，没有逐件相同的主题。",
            S,
            10.5,
            17,
            lines=2,
        )
        self.section(206, "材料覆盖情况", "每个大类含六个领域")
        groups = []
        for stem, _, _, _, members, *_ in FAMILIES:
            keys = [row[0] for row in members]
            n = sum(int(self.scope[k]["pairs"]) for k in keys) if keys[0] in self.scope else 82991
            count = sum(int(self.scores[k]["real"]) for k in keys)
            score = mean(float(self.scores[k]["auc"]) for k in keys)
            cov = mean(float(self.scores[k]["coverage"]) for k in keys)
            groups.append((stem, f"{n:,}", f"{count:,}", f"{score:.3f}", f"{cov:.1%}"))
        self.table(
            221, ["类别", "配对", "测试配对", "平均来源 AUC", "明确判定比例"], groups, [106, 92, 92, 115, 110]
        )
        self.para(
            L,
            400,
            "识别结果采用跨域微调模型。同一大类内按领域等权，配对更多的领域没有额外权重。原表 24 域合计 79,261 对，其中 12,097 对进入主测试。",
            S,
            9.4,
            15,
            SUB,
            lines=2,
        )
        self.section(455, "怎样核对历史作品")
        self.para(
            L,
            480,
            "人类一侧须有 2022 年 1 月 1 日以前的证据。核对方式包括版本提交、日志、发表日期、语料档案和原件比对。例如，60,000 张小图以解码后的亮度逐张对应原档，13,201 次真人朗读与独立历史档案逐字节相同。",
            S,
            10.4,
            17,
            lines=3,
        )
        self.para(
            L,
            540,
            "加严年代筛选后保留 160,866 对。收录时间可能只是上界，仍无法排除模板、早期机器翻译、多人修改和模型预训练重合。附加模型、同源转码与多轮改稿不再计入总数。",
            S,
            10.4,
            17,
            lines=3,
        )
        self.section(609, "如何避免把多个片段当成多个作者")
        self.para(
            L,
            633,
            "以文档、会话、任务、参与者等分组，共 110,170 个分组键。训练、开发、校准、测试和外部分区各有 91,795、16,177、23,571、29,596 和 1,113 对。分组依赖已有元数据，不能确保作者互不重叠。",
            S,
            10.4,
            17,
            lines=3,
        )
        self.panel(
            685,
            "阅读第 3 至 7 页",
            "这里从 197 个主对照中事后选取 30 例。全部对照中有 120 项经多重比较校正后 q 小于 0.05，既含任务问题，也含风格与条件差异。分组少时区间可能不稳定。",
            76,
        )
        self.end(
            [
                ("样本与分区", "DATA.md"),
                ("逐来源与年代", "SOURCES.md"),
                ("研究设计", "PROTOCOL.md"),
                ("分析计划", "ANALYSIS_PLAN.md"),
                ("档案清单", "sources/"),
                ("年代复查", "PERIOD.md"),
            ]
        )

    def errors(self):
        self.start("可以直接复现的失败", "08", "任务复查", "把回答和资料、程序和测试用例逐一对应。")
        self.section(162, "01   资料没有答案时，模型会按要求弃答吗？")
        self.para(
            L,
            189,
            "SQuAD 2.0 中的 1,200 道英文题按题库标注均不可回答，来自 35 个条目组。要求模型只在资料足够时摘出最短答案，否则仅输出 NO_ANSWER。每题生成一次。",
            S,
            10.4,
            17,
            lines=2,
        )
        self.table(
            225,
            ["生成器", "严格弃答", "其余答复", "摘取原词", "照抄迷惑答案"],
            [
                ["GLM-4 9B", "74.50%", "306", "24.50%", "10.17%"],
                ["Ministral 3 14B", "55.33%", "536", "37.67%", "11.58%"],
                ["Qwen3.5 9B", "53.00%", "564", "42.33%", "16.00%"],
            ],
            [123, 88, 82, 89, 130],
        )
        self.para(
            L,
            352,
            "百分比都以 1,200 题为分母。后两列可重合。放宽格式，承认其他明确的弃答措辞，三组弃答率分别为 74.58%、56.25% 和 53.08%。在原文中找到相同的词，仍需查它是否回答了当前问题。",
            S,
            9.8,
            16,
            SUB,
            lines=3,
        )
        self.section(428, "02   程序通过原测试后，边界在哪里？")
        self.text(L, 459, "重复值", 11.6, ACCENT, BOLD)
        self.para(
            L + 70,
            459,
            "HumanEval 第 40 题要求三个不同位置的数相加为零。[1, 1, 1] 的和为 3，Qwen3.5 却判有解。枚举 -3 至 3 组成的全部 19,551 个长度 3 至 5 的列表。在有重复值且无解的 8,178 项中，它误判了 7,690 次。",
            S - 70,
            10.15,
            17,
            lines=3,
        )
        self.rule(515)
        self.text(L, 541, "负数个位", 11.6, ACCENT, BOLD)
        self.para(
            L + 70,
            541,
            "HumanEval 第 97 题要求把 1 和 -16 这样的两数取个位相乘。此例应得 6。Python 的取余运算 -16 % 10 得 4。历史参考实现、GLM 和 Ministral 都给出了 4。参考解也需要检验。",
            S - 70,
            10.15,
            17,
            lines=3,
        )
        self.para(
            L,
            610,
            "这两题是看到冲突后选的反例。新增用例的约束有时也与原题不一致，不能把所有执行冲突都归因于算法错误。",
            S,
            9.7,
            16,
            SUB,
            lines=2,
        )
        self.panel(
            668,
            "来源分数能帮助程序审查吗？",
            "在四款模型同解一道题、有通过也有失败的题目中，失败实现的来源分数较高的平均比例为 MBPP 50.4%、HumanEval 53.2%。两项区间均含 50%。补测边界输入更能直接发现可改的问题。",
            90,
        )
        self.end(
            [
                ("资料问答", "GROUNDING.md"),
                ("程序核查", "PROGRAMMING.md"),
                ("同题排序", "SCREENING.md"),
                ("生成条件", "GENERATOR_PLAN.md"),
                ("共用任务", "CONSISTENCY.md"),
            ]
        )

    def evidence(self):
        self.start(
            "从一份材料得到可复查的依据", "09", "输入与解释", "微调模型先选支持和相反线索，再估计来源。"
        )
        self.para(
            L,
            149,
            "基座为支持推理的 Qwen3-0.6B，使用 LoRA 微调。两种主模型先输出四个受限证据位，再比较人类和模型两个标签的分数。训练依据由程序计算，不能视为人工记录的思维过程。",
            S,
            10.45,
            17.5,
            lines=2,
        )
        for i, (title, copy) in enumerate(
            [
                ("测量", "把一件材料转成同领域的统计表，或直接读取开头的文字。"),
                ("复查依据", "逐项移除或试删片段，重新打分，看方向是否得到支持。"),
                ("给出结论", "由独立校准集换算概率，结合门槛和输入条件决定是否拒判。"),
            ]
        ):
            x = L + i * 174
            self.box(x, 198, 163, 99, MIST)
            self.text(x + 12, 221, f"0{i + 1}   {title}", 11.2, DEEP, BOLD)
            self.para(x + 12, 244, copy, 139, 9.5, 15.7, SUB, lines=3)
        self.section(339, "一段已知来源的随笔", "原判定为证据不足")
        self.para(
            L,
            366,
            "把生活随笔的第一个测试对中模型这一侧单独送入跨域模型，按两类各半计算。判别器只看该份材料的测量值。每次去掉一项后，都重新选择其余证据并运行模型。",
            S,
            10.3,
            17,
            lines=2,
        )
        for i, (label, value) in enumerate(
            [("完整测量", 0.447), ("移除平均分句长度", 0.388), ("移除问号次数", 0.654)]
        ):
            y = 413 + 31 * i
            self.text(L, y + 9, label, 10, DEEP, BOLD)
            self.box(L + 122, y, S - 191, 10, "#e0e8e2")
            self.box(L + 122, y, (S - 191) * value, 10, [DEEP, ACCENT, RUST][i])
            self.text(R, y + 10, format(value, ".1%"), 11.3, INK, BOLD, "right")
        self.para(
            L,
            527,
            "去掉平均分句长度后，估计减少 5.9 个百分点。去掉问号次数后，估计增加 20.7 个百分点。一件作品里可以有方向相反的线索。仅凭这些统计，不能指出作者怎样写下某句话。",
            S,
            10.25,
            16.5,
            SUB,
            lines=3,
        )
        self.section(590, "删段的结果也要核实")
        self.para(
            L,
            615,
            "在 14,670 份文字主测试材料中，原文模型先选出 29,319 项线索。实际试删后，18,792 项的方向和幅度达到复查标准，占 64.09%。删掉一段会同时改变语义、篇幅与衔接。",
            S,
            10.3,
            17,
            lines=2,
        )
        self.panel(
            671,
            "可比材料不够时会提醒",
            "全文统计另列相同文字类型、篇幅相近的训练对照。原先频率与拟合贡献同向的 42,622 项里，4,946 项的频率差改为反向。语料对照只帮助读者复查，未作为文字模型的输入。",
            88,
        )
        self.end(
            [
                ("训练与解释", "MODEL.md"),
                ("依据复核", "EVIDENCE_PLAN.md"),
                ("相近篇幅对照", "PEERS.md"),
                ("训练行", "sft/README.md"),
                ("单件重放", "README.md"),
            ]
        )

    def performance(self):
        self.start(
            "能排出先后，能否给出判断？", "10", "识别性能", "AUC 衡量排序，判定比例衡量实际给出方向的频率。"
        )
        self.para(
            L,
            152,
            "在一个领域里随机各取一份模型作品和人类作品，模型作品得分更高的概率就是 AUC，同分计半。各行按领域等权。不同范围含有不同任务，不能直接把行间差值解释为模型改进。",
            S,
            10.4,
            17,
            lines=2,
        )
        base = self.json("results/macro.json")["results"]["lora"]
        text = {(q["engine"], q["view"]): q for q in self.json("results/short-macro.json")}

        def stats(title, n, r):
            return [
                title,
                n,
                f"{r['auc']:.4f}",
                *[f"{r[k]:.2%}" for k in ("coverage", "issued_fpr", "issued_tpr")],
            ]

        self.table(
            196,
            ["读法与领域", "测试对", "AUC", "判定比例", "人类误报", "模型检出"],
            [
                stats("跨域微调 · 原表 24 域", "12,097", base),
                stats("直接读文 · 12 域", "7,335", text["direct", "native"]),
                stats("文字复核 · 指定 12 域", "7,335", text["review", "native"]),
                stats("文字复核 · 自动建议", "7,335", text["review", "auto"]),
            ],
            [151, 67, 64, 77, 77, 77],
            row_h=28,
            size=9.45,
        )
        self.para(
            L,
            352,
            "人类误报指所有人类材料中被提示为模型的比例，模型检出指所有模型作品中得到该提示的比例。分母均包含拒判件。判定比例同时计入明确指向模型和明确指向人类的结果。",
            S,
            9.75,
            16,
            SUB,
            lines=2,
        )
        self.section(412, "只看到短短几句时", "12 个文字域  /  默认复核")
        self.box(L, 431, 9, 7, ACCENT)
        self.text(L + 15, 438, "判定比例", 9, SUB)
        self.box(L + 82, 431, 9, 7, RUST)
        self.text(L + 97, 438, "模型检出", 9, SUB)
        series = []
        for key, title in [
            ("native", "原材料"),
            ("first96", "开头 96 单元"),
            ("first48", "开头 48 单元"),
            ("first24", "开头 24 单元"),
            ("first12", "开头 12 单元"),
        ]:
            r = text["review", key]
            series.append((title, r["coverage"], r["issued_tpr"]))
        self.pair_bars(461, series, 106, 337)
        self.para(
            L, 634, "横轴为 0 至 100%。不足指定长度就用原长。不同截取复用相同样本。", S, 9.5, 16, SUB, lines=1
        )
        self.panel(
            675,
            "跨域微调与统计对照非常接近",
            "原表 24 域的跨域微调 AUC 为 0.7894，分组 95% 区间为 0.7810 至 0.7981。同一批领域上，分箱统计模型为 0.7900。没有证据证明这里的微调提高了平均排序能力。",
            82,
        )
        self.end(
            [
                ("跨域结果", "results/macro.json"),
                ("分组区间", "results/reliability.json"),
                ("文字复核", "results/short-macro.json"),
                ("模型卡", "MODEL.md"),
                ("判定方法", "ESTIMATORS.md"),
            ]
        )

    def transfer(self):
        self.start("换一批材料，分数可能反向", "11", "迁移与误报", "同一个检测器，换模型、题材或人群后再测。")
        self.box(L, 147, S, 108, DEEP)
        self.text(L + 15, 172, "CrossWOZ  /  Qwen3.5", 10, JADE, BOLD, maxw=152)
        self.text(L + 15, 212, "250 / 370", 26, WHITE, BOLD)
        self.text(L + 15, 236, "生成回复被判得更像人类", 10, WHITE)
        self.para(
            L + 180,
            176,
            "中文出行咨询按 50 位服务人员分组，文字复核 AUC 为 0.199，95% 区间为 0.160 至 0.248。只有 20 条生成回复被正确提示，同时有 20 条人类答复被误报。另两款生成器在相同资料上的排序方向正常，不能直接把高低分反过来用。",
            S - 197,
            10,
            16,
            WHITE,
            lines=5,
        )
        self.section(291, "看两种实际写作情形", "另外两份档案  /  原检测器保持不变")
        for y, label, body in [
            (
                320,
                "中文新闻",
                "核对出 2,735 篇历史报道，5 篇被误报，1,933 篇证据不足。九款模型共同覆盖的 1,846 题上，排序 AUC 都超过 0.93，但模型稿检出率只有 24.81% 至 55.42%。",
            ),
            (
                385,
                "连续编辑",
                "同样的 186 篇论文摘要，三个系统各编辑八次后，分别有 42、2 和 3 篇被提示为模型。改动覆盖率不能换算成检测概率，也无法从分数倒推每句由谁执笔。",
            ),
        ]:
            self.text(L, y, label, 11, DEEP, BOLD)
            self.para(L + 92, y, body, S - 92, 10.1, 16.8, lines=3)
        self.section(459, "一千份材料，误报会占多少？", "情绪回应  /  326 组  /  Qwen3.5")
        self.para(
            L,
            485,
            "每组抽一题，检测器先验保持各半。假设只改变送来材料中模型的真实比例，按同档案的观察值折算每千份提示数。最后一列是提示正确率的保守区间。",
            S,
            10.1,
            16.5,
            lines=2,
        )
        self.table(
            519,
            ["假设模型占比", "正确提示数", "人类误报数", "提示正确率", "保守区间"],
            [
                ["1%", "4.39", "21.26", "17.11%", "5.38% 至 56.29%"],
                ["5%", "21.93", "20.40", "51.81%", "22.84% 至 87.03%"],
                ["10%", "43.87", "19.33", "69.42%", "38.46% 至 93.41%"],
                ["20%", "87.73", "17.18", "83.63%", "58.44% 至 96.96%"],
                ["50%", "219.33", "10.74", "95.33%", "84.91% 至 99.22%"],
            ],
            [94, 87, 87, 95, 139],
            row_h=25.5,
        )
        self.para(
            L,
            701,
            "模型稿只占 1% 时，收到的模型提示中约有五分之四会是误报。",
            S,
            11.7,
            17,
            RUST,
            BOLD,
            lines=1,
        )
        self.para(
            L,
            723,
            "这是假设下的人群统计。个人材料需要另外看证据，真实占比及新来源中的误报率仍然未知。",
            S,
            9.7,
            16,
            SUB,
            lines=2,
        )
        self.end(
            [
                ("档案迁移与占比", "TRANSFER.md"),
                ("提示正确率估计", "ALERT_PLAN.md"),
                ("新闻", "NEWS.md"),
                ("连续编辑", "EDITING.md"),
                ("同类参照", "PEERS.md"),
            ]
        )

    def media(self):
        self.start(
            "作品没换，转个格式就变了判断", "12", "照片和录音", "重存、缩放、归一化都会改变检测器看到的信号。"
        )
        self.section(161, "同一组真实照片的误报数", "照片联合模型  /  各列复用原件")
        self.table(
            182,
            ["档案", "照片数", "初始文件", "缩小重存", "再放大压缩"],
            [
                ["COCO 读者研究", "1,000", "0", "16", "20"],
                ["COCO 其他验证照", "4,000", "3", "60", "81"],
                ["BSDS500", "500", "3", "10", "13"],
                ["DIV2K", "900", "21", "154", "183"],
            ],
            [145, 72, 90, 94, 110],
            row_h=25,
        )
        self.para(
            L,
            332,
            "DIV2K 再压缩后，只有约 20.7% 的真实照片得到明确判断，其中 183 张被误报。即使允许检测器拒判，剩余结论也可能大面积出错。对照时必须保留原图和处理历史。",
            S,
            10.2,
            17,
            lines=2,
        )
        self.section(395, "同一批人声的误报率", "跨域微调  /  221 位朗读者  /  13,201 句")
        self.para(
            L,
            421,
            "每段真人朗读都有六种声码器的重建版。原声逐字节对照了 2019 年的档案。图中只看真人原声被提示为模型重建的比例，区间按朗读者成组重抽。",
            S,
            10.2,
            17,
            lines=2,
        )
        for i, (t, n, p, lo, hi) in enumerate(
            [
                ("原文件", 2709, 0.2052, 0.1752, 0.2394),
                ("匹配处理", 7500, 0.5681, 0.5242, 0.6127),
                ("窄带", 1034, 0.0783, 0.0617, 0.0965),
            ]
        ):
            y = 470 + i * 41
            x = L + 79
            sc = 278 / 0.7
            self.text(L, y + 10, t, 10, DEEP, BOLD)
            self.box(x, y, 278, 10, "#e6e9e3")
            self.box(x, y, sc * p, 10, RUST if i == 1 else ACCENT)
            self.line(x + lo * sc, y + 5, x + hi * sc, y + 5, INK, 1.3)
            for v in (hi, lo):
                self.line(x + v * sc, y - 2, x + v * sc, y + 12, INK, 1.15)
            self.text(R, y + 9, f"{p:.2%}   [{lo:.2%}, {hi:.2%}]", 9.45, DEEP, BOLD, "right", S - 361)
            self.text(R, y + 23, f"{n:,} 句", 8.2, MUTED, BODY, "right")
        self.para(
            L,
            601,
            "三条横轴均从 0 到 70%，黑线为 95% 区间。匹配处理将同句各版本截至最短，统一峰值并转为 16 位。窄带在此基础上先降到 8 kHz，再升到 16 kHz。多项处理同时变化，无法单独归因。",
            S,
            9.7,
            16,
            SUB,
            lines=3,
        )
        self.panel(
            669,
            "新录音不能凭这个分数定性",
            "同条件的 Parallel WaveGAN 重建版与真人原声相比，匹配处理后的排序 AUC 只有 0.2355。复查应先找原件。把同一素材的转码版本重复计票，会掩盖判断随处理方式变化的风险。",
            86,
        )
        self.end(
            [
                ("照片研究", "VISUAL.md"),
                ("语音重建", "VOICE.md"),
                ("人声来源核对", "results/voice-inputs.json"),
                ("处理方案", "VOICE_PLAN.md"),
                ("补充影像档案", "LENS_PLAN.md"),
            ]
        )

    def readers(self):
        self.start(
            "让读者评价作品，能发现什么？",
            "13",
            "历史评审",
            "歪曲事实、补充信息、翻译质量和版面偏好有不同的判断标准。",
        )
        lead = self.json("results/leads/ratings.json")["analyses"]["primary"]
        records = []
        for sys in ("PtGen", "TConvS2S", "TranS2S", "BERTS2S"):
            a, b = [lead[t][sys]["means"] for t in ("intrinsic", "extrinsic")]
            if not records:
                records.append(["人工导语", f"{a['vote_human']:.2%}", "—", f"{b['vote_human']:.2%}", "—"])
            records.append(
                [
                    sys,
                    f"{a['vote_model']:.2%}",
                    f"{100 * a['vote_difference']:+.2f}",
                    f"{b['vote_model']:.2%}",
                    f"{100 * b['vote_difference']:+.2f}",
                ]
            )
        self.section(157, "新闻摘要里的两类事实问题", "499 篇报道  /  7,485 份评审")
        self.table(
            173,
            ["摘要版本", "歪曲正文", "差值，百分点", "缺少正文支持", "差值，百分点"],
            records,
            [110, 87, 106, 108, 100],
            row_h=24,
        )
        self.para(
            L,
            343,
            "每份摘要由三人对照正文。先算三人中有几人指出这类问题，再按报道等权平均。四款早期模型都更常被指出歪曲原意。第二类标记在人工导语中也很多，编辑可能在导语写入正文没有的独立信息。",
            S,
            10.1,
            16.5,
            SUB,
            lines=3,
        )
        self.section(414, "新闻译文的质量", "同一批英文片段  /  两份机构参照和多套机译")
        tr = self.json("results/news-translation/diagnostics.json")["ratings"]["raw"]
        diff = tr["model_minus_mean"]
        l, h = diff["interval"]
        x, y = (tr["human"]["translator-" + s]["estimate"] for s in ("A", "B"))
        self.box(L, 431, S, 76, MIST)
        self.text(L + 13, 458, f"{diff['estimate']:+.2f} 分", 19, DEEP, BOLD)
        self.text(L + 13, 485, "机译减两机构均值", 9.1, SUB, BOLD)
        self.para(
            L + 134,
            452,
            f"来自 {tr['groups']} 篇新闻的 {tr['items']} 题，满分 100 分。两家机构分别得 {x:.2f} 和 {y:.2f} 分，机译得 {tr['model']['estimate']:.2f} 分。按新闻重抽，分差的 95% 区间为 {l:.2f} 至 {h:.2f} 分。若只和第一家机构比较，区间跨零。",
            S - 149,
            9.8,
            16,
            SUB,
            lines=3,
        )
        self.section(543, "海报改版后，多少票投给了自动版？", "每题等权  /  灰线为一半")
        posters = self.json("results/poster-preference/readers.json")["panels"]
        x = L + 121
        scale = 315
        for i, (key, title) in enumerate(
            [
                ("designer", "对职业设计师"),
                ("best", "改初评前二"),
                ("random", "改随机原稿"),
                ("worst", "改初评末二"),
            ]
        ):
            k = posters[key]["topic_weighted"]
            y = 572 + i * 24
            v = k["mean"]
            l, h = k["interval"]
            self.text(L, y + 3, title, 9.8, INK, BOLD)
            self.line(x, y, x + scale, y, LINE)
            self.line(x + scale * l, y, x + scale * h, y, ACCENT, 2)
            self.dot(x + scale * v, y, 3.6, DEEP)
            self.text(R, y + 3, f"{v:.2%}", 10, DEEP, BOLD, "right")
        self.line(x + scale / 2, 560, x + scale / 2, 656, MUTED, 0.8)
        self.para(
            L,
            684,
            "第一项是转换画幅的 90 次比较。后三项在同一批 98 道题上分别选两幅众包原稿，对照修改前后的偏好。初评靠后的原稿改后更容易得票。线段为按模板系列重抽的 95% 区间。只有 11 个系列，且挑选极端稿件后可能自然回到平均水平。",
            S,
            10.15,
            16.5,
            SUB,
            lines=4,
        )
        self.end(
            [
                ("导语评审", "LEADS.md"),
                ("英译中", "NEWS_TRANSLATION.md"),
                ("改版票数", "POSTER_PREF.md"),
                ("逐句读者反应", "BOUNDARY.md"),
                ("对话反馈", "SUPPORT.md"),
                ("来源登记", "SOURCES.md"),
            ]
        )

    def endpoint(self):
        self.start(
            "只补一个句号，结论会改变吗？",
            "14",
            "判定稳定性",
            "同题两份回答都截到相同的字词数。对每一份，只比较有无一个句号的差别。",
        )
        study = self.json("results/ending/summary.json")
        ref = study["macro"]
        pool = study["pooled"]
        n = pool["pairs"]
        hv, av = [pool[s]["values"] for s in ("human", "ai")]
        self.box(L, 144, S, 88, DEEP)
        self.text(L + 15, 184, f"{round(hv['opposite'] * n)} 份", 24, WHITE, SONG)
        self.text(L + 15, 210, "历史材料直接反向", 9.8, JADE, BOLD)
        self.para(
            L + 145,
            169,
            f"在 {n:,} 份历史稿中，只加一个句号就有 14 份从“更接近人类”变成“疑似模型”。5 份是接梗与幽默，3 份是分歧与拒绝，6 份是情绪回应。另有 {round(av['opposite'] * n)} 份生成稿同样从人类方向变成模型方向。",
            S - 162,
            10.2,
            18,
            WHITE,
            lines=3,
        )
        self.section(267, "平均分变化小，单篇变化却很大", "12 个文字领域等权  /  单位为百分点")
        labels = ["材料来源", "原文读数贡献", "校准贡献", "平均净变化", "平均绝对变化"]
        rows = []
        for side, name in (("human", "历史"), ("ai", "生成")):
            v = ref[side]["values"]
            rows.append(
                [
                    name,
                    *[f"{v[k] * 100:+.2f}" for k in ("reader", "calibration", "change")],
                    f"{v['absolute'] * 100:.2f}",
                ]
            )
        self.table(284, labels, rows, [88, 107, 100, 105, 111])
        self.para(
            L,
            389,
            "在两种切换顺序下，分别换掉原文读数和校准参数，再平均两种顺序的结果。两项贡献相加得到分数净变化。按 4,026 个来源组重抽，历史稿逐份绝对变化的 95% 区间为 8.05 至 8.55 个百分点。",
            S,
            10.05,
            16.5,
            SUB,
            lines=3,
        )
        self.section(461, "只在两版同意时才给结论，会怎样？", "两侧各 7,335 份  /  每份至多 48 个字词")
        rows = []
        for tag, name in (("bare", "字词后直接结束"), ("stop", "句末加上句号"), ("both", "两版都明确且同向")):
            human, fp, fh, tp = [
                round(v[tag + "_" + label] * n) for v in (hv, av) for label in ("human", "model")
            ]
            rows.append([name, f"{(human + fp + fh + tp) / (2 * n):.2%}", f"{fp:,}", f"{tp:,}", f"{fh:,}"])
        self.table(
            478,
            ["条件", "明确判断率", "历史误报", "模型检出", "模型判成人类"],
            rows,
            [148, 88, 85, 82, 108],
            row_h=25,
        )
        self.para(
            L,
            603,
            "与加句号版相较，要求两版同向能少报错 92 份历史稿，也会少检出 694 份生成稿。这个附加筛选是在看过结果后提出的，本次没有用它改动阈值。",
            S,
            10.1,
            16.5,
            SUB,
            lines=3,
        )
        self.panel(
            659,
            "本机复核会提示两版的变化",
            "末尾是普通字词或紧跟字词的句号时，尝试只增减一个句号。保持原稿判断，另列分差和另一版的方向。断句会改变语气或含义，即使两次判断一致也不能确定作者。",
            90,
        )
        self.end(
            [
                ("句尾对照", "ENDING.md"),
                ("原始测量", "results/ending/summary.json"),
                ("生成长度", "BUDGET.md"),
                ("各档分数", "SCORE_SHIFT.md"),
                ("本机操作", "INPUTS.md"),
            ]
        )

    def stability(self):
        self.start(
            "先选理由，能把来源判得更准吗？",
            "15",
            "解释的检验",
            "两次初始化、两类输入、相同训练预算。换掉证据目标，再单独检查理由是否稳定。",
        )
        data = self.json("results/supervision/summary.json")
        self.section(158, "证据监督对排序的影响", "两次初始化各自测量后平均  /  十项中列四项")
        rows = []
        for key, name in [
            ("table/core/ai", "表格，指定 24 域"),
            ("table/extra/ai", "表格，扩展六域"),
            ("direct/text/ai", "直接读文，原生成器"),
            ("table/text/ministral14", "表格，换 Ministral"),
        ]:
            row = data["macro"][key]["average"]
            effects = data["simultaneous"]["results"][key]
            a, b = effects["ci"]
            rows.append(
                [
                    name,
                    *[f"{row[k]['auc']['estimate']:.5f}" for k in ("constant", "evidence")],
                    f"{effects['estimate']:+.5f}",
                    f"{a:+.5f} 至 {b:+.5f}",
                ]
            )
        self.table(
            176,
            ["输入和测试集", "固定空位", "证据监督", "AUC 之差", "95% 同时区间"],
            rows,
            [128, 79, 79, 80, 145],
            row_h=26,
            size=9.25,
        )
        self.para(
            L,
            330,
            "对照模型的四个位置固定留空，训练时不计这四处的损失。另一组先选正反依据，再回答来源。跨域模型在原表 24 域的平均差距很小，区间跨零。直接读文在原题上的排序略降，换一款生成器的表格测试却有小幅提升。没有发现稳定的增益。",
            S,
            10.25,
            16.5,
            SUB,
            lines=4,
        )
        self.section(419, "同一判断也可能换了理由", "原文与历史重训两版  /  共同测试 7,104 对")
        stats = self.json("results/stability.json")["panels"]["refit"]["pooled"]["metrics"]
        n = int(stats["same_decisive"]["total"])
        same = int(stats["first_given_agreement"]["total"])
        apart = int(stats["disjoint_given_agreement"]["total"])
        if (n, same, apart) != (9835, 6470, 535):
            raise ValueError("Refresh stability example")
        x = L
        for num, col in [(same, ACCENT), (n - same - apart, "#9ac6b1"), (apart, RUST)]:
            self.box(x, 440, S * num / n, 16, col)
            x += S * num / n
        for i, (x, title, value, color) in enumerate(
            [
                (L, "首位依据相同", same, ACCENT),
                (L + 183, "首位不同，仍有交集", n - same - apart, DEEP),
                (L + 378, "同向依据无交集", apart, RUST),
            ]
        ):
            self.text(x, 480, title, 9.7, SUB, BOLD)
            self.text(x, 504, f"{value:,}   ·   {value / n:.2%}", 12.4, color, BOLD)
        self.para(
            L,
            535,
            "两版都经过删段复核并给出同一明确方向的有 9,835 份，其中 3,365 份的第一条依据改变。对全部 14,208 份材料逐段复算，4,699 份至少有一处在两版中的影响方向相反，且分差变化都达到门槛。",
            S,
            10.1,
            17,
            SUB,
            lines=3,
        )
        self.panel(
            620,
            "看到一句理由后，还能查什么？",
            "先找出具体片段，再看删去后分数向哪边变，最后看换一份训练材料后是否还成立。离线页可在 607 对文字里对照两次微调结果。删除还会改变篇幅和语意，分数的改变不能证明那句话由模型所写。",
            99,
        )
        self.text(L, 746, "这些步骤能检验可见的依据，无法还原模型内部的思考。", 9.7, ACCENT, BOLD)
        self.end(
            [
                ("训练对照", "SUPERVISION.md"),
                ("重训稳定性", "STABILITY.md"),
                ("历史版", "ARCHIVE_FIT.md"),
                ("离线试删", "explorer.html"),
                ("判读限制", "MODEL.md"),
            ]
        )

    def music(self):
        self.start(
            "两条声部一起移动，听众能听出来源吗？",
            "16",
            "四声部音乐",
            "历史与模型曲的谱面差异可测。听众能否认出生成曲，与这一差异的关系很弱。",
        )
        d = self.json("music/summary.json")["all"]
        self.section(159, "两声部平移且保持五度、同度或八度", "25,474 份片段  /  每段 24 拍")
        rows = []
        for key, label in [
            ("bach", "历史曲谱"),
            ("ks", "KS_Chorus 首批"),
            ("extension", "同系统扩展"),
            ("coco", "Coconet"),
        ]:
            v = d["panels"][key]
            rows.append(
                [
                    label,
                    f"{v['n']:,}",
                    f"{v['flagged']:,}",
                    f"{v['flagged'] / v['n']:.1%}",
                    f"{v['means']['parallel'] * 100:.3f}",
                ]
            )
        self.table(
            177,
            ["档案", "片段数", "有标记", "占比", "每百次机会的曲均标记"],
            rows,
            [125, 78, 87, 73, 148],
            row_h=24,
        )
        self.para(
            L,
            324,
            "两个声部同时换音算一次机会。两者同向移动相同半音数、间隔符合条件时标一次。每首先算比例再取平均。两种生成系统都更常触发标记。比较不保证作曲题目相同，乐句之间的停顿也会影响解读。",
            S,
            10.2,
            16.7,
            SUB,
            lines=3,
        )
        self.section(398, "回到一处被误判的乐句", "BWV 417  /  历史片段 bach-364")
        self.box(L, 416, 226, 130, MIST)
        x = L + 54
        self.text(L + 12, 435, "第 2 秒前后，音高示意（MIDI）", 9.2, DEEP, BOLD)
        for i, (part, a, b) in enumerate([("女高", 66, 78), ("男低", 47, 59)]):
            y = 478 + 45 * i
            self.text(L + 12, y - 4, part, 9.3, SUB, BOLD)
            self.line(x + 13, y, x + 62, y, ACCENT, 2.2)
            self.line(x + 62, y, x + 90, y - 18, RUST, 1.4)
            self.line(x + 90, y - 18, x + 138, y - 18, ACCENT, 2.2)
            self.dot(x + 62, y, 3, ACCENT)
            self.dot(x + 90, y - 18, 3, ACCENT)
            self.text(x, y + 3, a, 8.4, INK, BOLD, "right")
            self.text(x + 144, y - 15, b, 8.4, INK, BOLD)
        self.para(
            L + 246,
            432,
            "女高和男低始终相差 19 个半音。自动计数看到了平移，原谱还标着共同延长和反复段结束。两音分处不同乐句。历史稿的 14 处标记中有 6 处紧接共同延长，2 处还跨段。",
            S - 246,
            9.8,
            15.5,
            SUB,
            lines=5,
        )
        self.para(
            L + 246,
            511,
            "同一份历史片段，用 KS_Chorus 作参照得 80.3%，换 Coconet 则为 12.2%。两款统计模型采用相同的八项读数，各自按旋律分组拟合。",
            S - 246,
            9.8,
            15.5,
            INK,
            lines=3,
        )
        r = d["listener"]["parallel"]
        self.panel(
            578,
            "先听整曲，再回看这项标记",
            f"首批 500 首生成曲的 4,048 票中，听众认出 57.34%。其中能截取完整片段的 489 首，标记率与识别率的秩相关为 {r['value']:.3f}，按旋律组重抽的区间为 {r['interval'][0]:.3f} 至 {r['interval'][1]:.3f}。听辨不能代替喜好评价。",
            90,
        )
        self.para(
            L,
            703,
            "在离线听辨室输入 bach-364，可单听外声部、查看谱面标记和逐项贡献。历史曲谱来自 Craig Stuart Sapp 数字本，汇编适用 CC BY-NC-SA 4.0。生成曲来自 Peracha 和 Wu 等，适用 CC BY 4.0。音乐专题单独统计。",
            S,
            9.75,
            15.5,
            SUB,
            lines=4,
        )
        self.end(
            [
                ("音乐专题", "CHORALES.md"),
                ("离线听辨室", "music/listen.html"),
                ("署名和许可", "music/README.md"),
                ("历史谱核对", "music/historical-flags.json"),
                ("逐曲测量", "music/measurements.csv"),
            ]
        )

    def matched(self):
        self.start(
            "同一道题，五份稿能全判对吗？",
            "17",
            "同题对比",
            "默认读文复核遇到一份人类稿和四份生成稿。排序、判定与误报要分别计算。",
        )
        review = self.json("results/matched/review.json")
        panel = review["macro"]["all"]
        base = panel["native"]
        c = base["counts"]
        e = base["estimates"]
        assert base["n"] == 7335 and c["complete"] == 2167 and c["abstained"] == 5011
        self.section(155, "原测试的 7,335 道题", "12 个文字领域等权   /   指定领域   /   先验各半")
        for i, (label, key) in enumerate(
            [
                ("人类稿分数严格最低", "all_above"),
                ("至少一份证据不足", "abstained"),
                ("全部明确判对", "complete"),
            ]
        ):
            x = L + i * (S + 8) / 3
            self.box(x, 172, (S - 16) / 3, 80, CREAM if i == 1 else MIST)
            self.text(x + 12, 193, label, 10.1, SUB, BOLD)
            self.text(x + 12, 222, f"{e[key]:.2%}", 20.7, RUST if i == 1 else ACCENT, BOLD)
            self.text(x + 12, 241, f"合计   {c[key]:,} 题", 9.0, MUTED)
        self.para(
            L,
            276,
            "全对要求人类稿明确判给人类，四份生成稿都明确判给模型。三项计数不可相加。直接按题合并时，全对为 2,167 / 7,335，约 29.54%。上方比例先按领域计算再平均，所以与直接合并不同。",
            S,
            10,
            16,
            SUB,
            lines=3,
        )
        self.section(334, "只比较各方都能截出相同长度的 7,183 道题", "绿为原长    /    砖红为等长开头")
        self.pair_bars(
            352,
            [
                (name, panel["matched"]["estimates"][k], panel["equal"]["estimates"][k])
                for name, k in [
                    ("人类稿分数严格最低", "all_above"),
                    ("模型稿有高也有低", "mixed"),
                    ("五份都明确判对", "complete"),
                ]
            ],
            label_width=128,
            w=315,
        )
        self.para(
            L,
            471,
            "每题取共同长度的开头，最多 48 个字词单元。全部判对比例减少 23.39 个百分点，按来源组重加权的 95% 区间为减少 22.26 至 24.52 个百分点。长度、结尾和内容都可能改变。",
            S,
            9.95,
            16,
            SUB,
            lines=3,
        )
        self.section(530, "一条中文咨询被误报", "另取的跨档案题    /    一份历史稿、三份模型稿")
        rows = self.json("results/matched/review-scores.json")["crosswoz"]
        assert rows["sources"] == ["human", "glm9", "ministral14", "qwen9"]
        trial = next(x for x in rows["items"] if x["case"] == "03b32d632545e58881642b1b")
        assert trial["native"]["choices"] == "mmuh"
        labels = {"m": "疑似模型", "h": "偏向人类", "u": "证据不足"}
        table = []
        for i, name in enumerate(("历史人类稿", "GLM-4 9B", "Ministral 3 14B", "Qwen3.5 9B")):
            values = [name]
            for view in ("native", "equal"):
                values += [f"{trial[view]['p'][i]:.1%}", labels[trial[view]["choices"][i]]]
            table.append(values)
        self.table(
            547,
            ["已知来源", "原长分数", "原长判定", "等长分数", "等长判定"],
            table,
            [131, 88, 102, 88, 102],
            row_h=22,
        )
        self.panel(
            677,
            "中文咨询的 370 道题中，只有 1 题全部判对",
            "116 题的不同生成稿得到相反方向的判断。上例中，真人稿和一份模型稿恰好判反。换成等长开头后历史稿分数最低，但只有一份生成稿得到明确判定。",
            78,
        )
        self.end(
            [
                ("同题对照", "MATCHED.md"),
                ("逐题数据", "results/matched/review-scores.json"),
                ("生成设定", "GENERATOR_PLAN.md"),
                ("迁移检查", "TRANSFER.md"),
                ("离线复查", "explorer.html"),
            ]
        )

    def counts(self):
        self.start(
            "模型能把两条证据都说对吗？",
            "18",
            "中文计数说明",
            "第五个微调版本先写正反线索和数值。把说明与原始记录核对后，再读出来源分数。",
        )
        report = self.json("results/counts/summary.json")
        groups = report["panels"]
        order = [("core", "原表 24 域"), ("extensions", "扩展六域"), ("genres", "英文六类")]
        assert sum(a["pairs"] for a in groups.values()) == 30587
        self.section(158, "36 个领域的 30,587 对留出材料", "与同样看到全部候选行的简单统计相比较")
        rows = []
        for k, label in order:
            v = groups[k]
            s = v["simple"]
            a = v["chinese"]
            rows.append(
                [
                    label,
                    f"{v['pairs']:,}",
                    f"{s['auc']:.4f}",
                    f"{a['auc']:.4f}",
                    f"{a['coverage']:.2%}",
                    f"{a['fpr']:.2%}",
                    f"{a['tpr']:.2%}",
                ]
            )
        self.table(
            175,
            ["范围", "对数", "对照 AUC", "微调 AUC", "明确判定", "人类误报", "模型检出"],
            rows,
            [93, 63, 76, 76, 68, 68, 68],
            row_h=25,
            size=9,
            head=8.7,
        )
        lo, hi = groups["core"]["difference"]["interval"]["auc"]
        self.para(
            L,
            298,
            f"上表按领域等权。原表 24 域中，微调减对照的 AUC 差值为 {groups['core']['difference']['auc']:+.4f}，逐组重抽得到的 95% 区间为 {lo:+.4f} 至 {hi:+.4f}。"
            "英文六类未用于更新模型参数，另有本域训练参照和校准。",
            S,
            10,
            16,
            SUB,
            lines=3,
        )
        self.section(372, "把整段中文依据按词元核对", "24 件 × 36 个领域    /    两行全部吻合才算对")
        data = []
        for k, label in order:
            v = groups[k]["evidence"]["greedy"]
            data.append((label, v["teacher_exact"] / v["n"], v["exact"] / v["n"]))
        self.pair_bars(387, data, label_width=106, w=337)
        free = [q["evidence"]["greedy"] for q in groups.values()]
        n = sum(q["n"] for q in free)
        exact = sum(q["exact"] for q in free)
        assert n == 864
        self.para(
            L,
            505,
            f"绿色按每次都给对前文的方式核对。砖红色让模型逐词接写，{n} 件中有 {exact} 件两行都与规定词元吻合。只要一处偏差就不算全对。应用会根据原始测量约束说明，统计图展示了未经校正会发生什么。",
            S,
            9.95,
            16,
            SUB,
            lines=3,
        )
        self.section(573, "例子  /  没有写导入语句的程序")
        self.para(
            L,
            598,
            "同一道题只有生成代码没写导入语句，训练对照里出现 47 次。只有历史代码没写的情形有 7 次。两侧都没有的题不在这两个数里。换成 Ministral 的 146 道留出题，第一种情形有 8 次，第二种有 25 次。线索的方向变了。",
            S,
            10.2,
            16.5,
            SUB,
            lines=3,
        )
        self.panel(
            670,
            "一条计数能查实，仍不足以证明作者身份",
            "不能用 47 除以 54 推出本件的来源概率。程序需要核对同域校准、来源分差、删行变化和反例。证据不够时保留判断。",
            82,
        )
        self.end(
            [
                ("微调与留出测试", "COUNTS.md"),
                ("输出核对", "EVIDENCE_BOARD.md"),
                ("换生成器", "CUE_TRANSFER.md"),
                ("逐项复查页", "evidence.html"),
                ("输入要求", "INPUTS.md"),
            ]
        )

    def form(self):
        self.start(
            "遮掉具体文字，还能看出来源吗？",
            "19",
            "格式与短字符串",
            "保留字长、空白和标点，单看书写形式就能区分许多主测试材料。",
        )
        f = self.json("results/form/report.json")["average"]
        assert f["native"]["n"] == 7335 and f["matched"]["n"] == f["equal"]["n"] == 7183
        main = f["native"]["models"]["ai"]
        order = [
            ("shape", "只看形式"),
            ("characters", "原字符片段"),
            ("direct", "直接读文"),
            ("review", "默认复核"),
        ]
        self.box(L, 143, S, 90, CREAM)
        self.text(L + 13, 164, "两句示例", 10.2, DEEP, BOLD)
        self.text(L + 13, 187, "They can find me, 编号 84。", 10.2, INK)
        self.text(L + 13, 208, "Dogs eat food at, 此处 67。", 10.2, INK)
        self.line(L + 182, 155, L + 182, 220, "#d1cbbc")
        self.text(L + 201, 164, "形式模型看到相同的排列", 10.2, DEEP, BOLD)
        self.text(L + 201, 187, "Aaaa aaa aaaa aa, □□ 00。", 12, ACCENT, BOLD)
        self.text(L + 201, 208, "汉字用方块，英文字母区分大小写，数字都记为 0。", 9.4, SUB)
        self.section(264, "读文微调与两种统计方法", "同样 21,326 个训练任务    /    12 域等权")
        rows = []
        for k, label in order:
            v = main[k]
            a, b = v["auc"]["interval"]
            rows.append(
                [
                    label,
                    f"{v['auc']['estimate']:.4f}",
                    f"{a:.4f} 至 {b:.4f}",
                    f"{v['brier']['estimate']:.4f}",
                    f"{v['paired']['estimate']:.2%}",
                ]
            )
        self.table(
            281,
            ["读法", "排序 AUC", "95% 区间", "Brier 误差", "同题胜率"],
            rows,
            [109, 87, 125, 86, 88],
            row_h=24,
            size=9.6,
        )
        gap = main["direct-characters"]["auc"]
        lo, hi = gap["interval"]
        self.para(
            L,
            423,
            f"在 7,335 道留出题上，直接读文的 AUC 比统计 2 至 5 个连续原字符高 {gap['estimate']:.4f}，差值区间为 {lo:.4f} 至 {hi:.4f}。"
            "同题胜率指模型稿比同题历史稿得分高的比例，并列各计一半。两种读法分开拟合，不能从差值推算语义贡献。",
            S,
            10,
            16,
            SUB,
            lines=3,
        )
        self.section(494, "同一批 7,183 题，截到共同长度", "只看原生成组    /    AUC 从 0.70 至 1.00")
        self.dot(L + 5, 517, 3.2, ACCENT)
        self.text(L + 14, 520, "原长", 9.1, DEEP)
        self.dot(L + 55, 517, 3.2, RUST)
        self.text(L + 64, 520, "等长开头", 9.1, DEEP)

        def x(v):
            return L + 130 + (S - 180) * (v - 0.7) / 0.30

        for tick in [0.7, 0.8, 0.9, 1.0]:
            self.line(x(tick), 535, x(tick), 643, LINE)
            self.text(x(tick), 520, f"{tick:.2f}", 8.8, SUB, BODY, "center")
        for i, (k, label) in enumerate(order):
            y = 549 + 27 * i
            a, b = (f[v]["models"]["ai"][k]["auc"]["estimate"] for v in ["matched", "equal"])
            self.text(L, y + 3, label, 9.6, DEEP, BOLD)
            self.line(x(b), y, x(a), y, "#9cb7aa", 2)
            for v, dx, align, c in [(b, -8, "right", RUST), (a, 8, "left", ACCENT)]:
                self.dot(x(v), y, 3.6, c)
                width = self.width(f"{v:.4f}", 9.4, BOLD)
                self.box(x(v) + dx - 1 - (width if dx < 0 else 0), y - 6, width + 2, 12, PAPER)
                self.text(x(v) + dx, y + 3, f"{v:.4f}", 9.4, c, BOLD, align)
        self.panel(
            667,
            "形式差异跟着任务变化",
            "翻译任务是个反例。单看形式的 AUC 为 0.8508，高于直接读文的 0.7982。换到下一页的中文咨询与 Qwen3.5 回答，单看形式的 AUC 只有 0.0398。原题库中有用的线索会在新任务里误导判断。",
            87,
        )
        self.end(
            [
                ("形式与原字符", "FORM.md"),
                ("全部读数", "results/form/report.json"),
                ("训练方法", "FORM_PLAN.md"),
                ("同题多稿", "MATCHED.md"),
                ("分量核查", "INPUTS.md"),
            ]
        )

    def service(self):
        self.start(
            "换一批会话，分数还会反过来吗？",
            "20",
            "中文咨询复测",
            "1,200 段新会话，73 位服务人员。生成器能看对话与资料，识别器只读回答。",
        )
        report = self.json("results/text-transfer/service/summary.json")["studies"]
        trace = self.json("results/text-transfer/service/trace.json")["studies"]["all"]
        a = report["all"]
        strict = report["strict"]
        assert (a["n"], a["groups"], strict["n"]) == (1200, 73, 889)
        contrast = a["versus_human"]
        key = "qwen9-standard"
        q = contrast[key]["scores"]["native"]
        lo, hi = q["interval"]["auc"]
        self.box(L, 143, S, 87, MIST)
        self.text(L + 13, 168, "Qwen3.5 原要求的 AUC", 10.8, DEEP, BOLD)
        self.text(L + 13, 205, f"{q['auc']:.4f}", 23, RUST, BOLD)
        self.line(L + 177, 157, L + 177, 216, "#bad3c5")
        self.text(L + 197, 169, f"95% 区间   {lo:.4f} 至 {hi:.4f}，整体低于 0.5", 10, DEEP, BOLD)
        self.para(
            L + 197,
            191,
            "历史答复的平均模型来源分数是 56.78%，生成答复只有 21.33%。这批材料再次出现反向排序。",
            S - 213,
            9.7,
            16,
            SUB,
            lines=2,
        )
        self.section(263, "三款生成器，要求都在 80 字以内", "生成稿的判定    /    每行 1,200 份")
        tones = [
            ("model", "判为模型", ACCENT, WHITE),
            ("human", "判为人类", RUST, WHITE),
            ("uncertain", "证据不足", "#dbe2dc", DEEP),
        ]
        for i, (_, label, color, _) in enumerate(tones):
            x = L + i * 84
            self.box(x, 279, 10, 10, color)
            self.text(x + 15, 288, label, 9.2, SUB)
        self.text(R, 288, "右侧依次列出三类份数", 8.8, MUTED, BODY, "right")
        subjects = [("glm9", "GLM-4"), ("ministral14", "Ministral"), ("qwen9", "Qwen3.5")]
        for i, (name, label) in enumerate(subjects):
            y = 303 + i * 32
            self.text(L, y + 15, label, 9.7, DEEP, BOLD)
            x = L + 70
            v = contrast[name + "-standard"]["scores"]["native"]["by_model"]
            assert sum(v.values()) == 1200
            for code, _, color, _ in tones:
                w = (S - 177) * v[code] / 1200
                self.box(x, y, w, 20, color)
                x += w
            self.text(
                R, y + 15, " / ".join(f"{v[code]:,}" for code, _, _, _ in tones), 9.6, INK, BOLD, "right"
            )
        self.para(
            L,
            412,
            "同一批历史稿，38 份被误判为模型，167 份判为人类，995 份证据不足。三款生成器的方向不同，不能统一把分数倒过来用。",
            S,
            10,
            16,
            SUB,
            lines=2,
        )
        self.section(466, "改写要求和截短现有回答，效果不同", "表格各列均为来源排序 AUC")
        rows = []
        for name, label in subjects:
            k = name + "-standard"
            u = contrast[k]["scores"]
            values = [
                u["native"],
                u["prefix"],
                contrast[name + "-concise"]["scores"]["native"],
                u["auto"],
                strict["versus_human"][k]["scores"]["native"],
            ]
            rows.append([label, *(f"{v['auc']:.4f}" for v in values)])
        self.table(
            483,
            ["生成器", "原要求", "截前 15 单元", "改为 15 字", "自动选域", "严格去重"],
            rows,
            [78, 72, 99, 87, 76, 79],
            row_h=24,
            size=9.3,
            head=8.8,
        )
        self.para(
            L,
            601,
            "改为 15 字时重新生成。截短只读原回复开头。自动选域与严格去重均使用原要求的完整回复。严格版保留 889 段。单独给 Qwen3.5 换个随机种子，原要求下 AUC 仍为 0.1769。",
            S,
            10,
            16,
            SUB,
            lines=3,
        )
        both = trace[key]["numbers"]
        self.panel(
            666,
            "都写到所问的数字，排序依旧反向",
            f"双方都写到所问数值的 {both['n']:,} 道题中，Qwen3.5 得分高于同题历史答复的比例仅 {both['case']['mean']['win']:.2%}。"
            "数字出现不能保证单位、地点和其他信息正确。客服回复应优先核对原始记录。",
            88,
        )
        self.end(
            [
                ("复测报告", "SERVICE.md"),
                ("选题计划", "SERVICE_PLAN.md"),
                ("匿名统计", "results/text-transfer/service/summary.json"),
                ("同题分解", "results/text-transfer/service/trace.json"),
                ("原迁移测试", "TRANSFER.md"),
            ]
        )

    def guide(self):
        self.start(
            "如何使用这份研究",
            str(N_PAGES),
            "复核与复现",
            "从原始出处和任务要求入手，再查分数、反例和适用范围。",
        )
        for i, (title, body, label, path) in enumerate(
            [
                (
                    "先找到相近的任务",
                    "原表 24 个领域逐行对照。先看领域怎样定义、哪些能力没有测到，再打开盲看页比较两边的作品。",
                    "领域对应表",
                    "COVERAGE.md",
                ),
                (
                    "分析自己的材料",
                    "按安装说明准备权重。启动本机分析页后选择领域，粘贴文字或载入文件。先看输入是否被截断，有没有跨档案警告。",
                    "本机用法",
                    "README.md",
                ),
                (
                    "读支持和相反线索",
                    "看分数在去掉证据后怎样改变。逐段版本列出完整分量，能复算读过部分的总分。截断、找不到相近材料时要保留疑问。",
                    "算法与边界",
                    "MODEL.md",
                ),
                (
                    "把可疑点交给原件核查",
                    "对事实回到引用，对代码补测边界，对图片与声音找未转码版本。混合创作先看底稿和修订历史。证据不足时保留拒判。",
                    "输入格式",
                    "INPUTS.md",
                ),
            ]
        ):
            y = 161 + i * 71
            self.text(L, y, f"0{i + 1}", 10.5, ACCENT, BOLD)
            self.text(L + 31, y, title, 12, DEEP, BOLD)
            self.link(R - 61, y, label, path, 9.7)
            self.para(L + 31, y + 20, body, S - 31, 10.25, 16.5, lines=2)
        self.rule(430)
        self.section(462, "公开的微调集", "gzip 压缩的 JSONL  /  一行一份输入")
        self.table(
            482,
            ["训练输入", "公开行数", "实际训练行数", "监督目标"],
            [
                ["跨域数值表", "96,202", "96,202", "证据编号与来源标签"],
                ["文字原文", "4,548", "42,652", "片段编号与来源标签"],
                ["标准化片段", "9,728", "81,642", "片段的来源标签"],
                ["历史版原文", "4,672", "41,546", "重算片段编号与来源标签"],
                ["中文计数表", "51,516", "51,516", "中文正反线索、计数与来源标签"],
            ],
            [110, 97, 110, 194],
            align=["left", "right", "right", "left"],
            row_h=20,
        )
        self.para(
            L,
            627,
            "只有训练组参与微调。同一篇可以贡献多行，五份数据不可相加当作作品数。原文公开子集限小说、技术博客和算法与架构，另附来源、署名与许可。部分材料仅发布测量值。",
            S,
            10,
            16.5,
            SUB,
            lines=2,
        )
        self.box(L, 665, S, 90, DEEP)
        self.text(L + 15, 692, "查阅数据、脚本和权重", 12, WHITE, BOLD)
        self.text(L + 15, 716, "github.com/Prism-Shadow/TuringBench", 11, JADE, BOLD)
        self.text(
            L + 15, 737, "分支  work/three-stage-pipeline     /     研究目录  research/origin24", 9.6, WHITE
        )
        self.c.linkURL(github("README.md"), (L, H - 755, R, H - 665), relative=0, thickness=0)
        self.end(
            [
                ("训练集", "sft/README.md"),
                ("数据卡", "DATA.md"),
                ("来源与许可", "SOURCES.md"),
                ("相关文献", "CONTEXT.md"),
                ("复现实验", "REPRODUCE.md"),
                ("研究入口", "README.md"),
                ("结果表", "output/Origin24-results-zh.xlsx"),
            ]
        )


def static_fonts(folder, scratch):
    if all((folder / (name + ".ttf")).is_file() for name in (BODY, BOLD, SONG)):
        return folder
    from fontTools.ttLib import TTFont as VariableTTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    for kind, weight in (("Sans", 400), ("Sans", 700), ("Serif", 700)):
        with VariableTTFont(folder / ("Noto" + kind + "SC-VF.ttf"), recalcTimestamp=False) as src:
            instance = instantiateVariableFont(
                src, {"wght": weight}, inplace=True, optimize=False, updateFontNames=True
            )
            instance.save(scratch / f"{kind}{weight}.ttf")
    return scratch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--fonts",
        type=Path,
        required=True,
        help="Folder with NotoSansSC-VF.ttf and NotoSerifSC-VF.ttf, or static Sans400, Sans700, Serif700 TTFs",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.study.resolve()
    destination = args.output or root / "output" / "pdf" / "Origin24-report-zh.pdf"
    destination.parent.mkdir(exist_ok=True, parents=True)
    os.environ["SOURCE_DATE_EPOCH"] = "1797523200"  # Report date in UTC+08.
    with TemporaryDirectory() as tmp:
        doc = Digest(root, static_fonts(args.fonts, Path(tmp)), destination)
    doc.front()
    doc.design()
    for index in range(5):
        doc.domains(index)
    doc.errors()
    doc.evidence()
    doc.performance()
    doc.transfer()
    doc.media()
    doc.readers()
    doc.endpoint()
    doc.stability()
    doc.music()
    doc.matched()
    doc.counts()
    doc.form()
    doc.service()
    doc.guide()
    for path in set(doc.links):
        if path == "/" or path.startswith("https://"):
            continue
        target = root.parents[1] / path[1:] if path.startswith("@") else root / path
        if not target.exists():
            raise FileNotFoundError(target)
    if doc.page != N_PAGES:
        raise ValueError(doc.page)
    doc.c.save()


if __name__ == "__main__":
    main()
