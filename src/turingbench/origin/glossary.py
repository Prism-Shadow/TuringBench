"""Generate a compact public dictionary for all measurements used as candidate evidence."""

from __future__ import annotations

from . import event_trace, image_trace, media_trace, program_trace, text_trace, writing
from .catalog import ACTIONS, IMAGES, RELEASE, schema

FILE = RELEASE / "MEASUREMENTS.md"
TEXT = {
    "chars": "规范化后的 Unicode 字符个数，含保留的空白与标点。",
    "units": "汉字每字计一，英文按词，数值按表达计。字词匹配时统一转为小写。",
    "sentences": "按句末停顿标记切分。只数含有效单元的句子。全文没有有效句时按一句计。",
    "sent_mean": "句内字词数的平均值。没有有效句时按一句零单元计算。",
    "sent_range": "最长句的字词数减去最短句的字词数。",
    "sent_cv": "对句内字词数求总体标准差，除以平均长度，分母至少为 1。",
    "clause_mean": "按句末、逗号、分号、冒号和顿号再分。取有字词的分句的平均长度。没有有效分句时按 1 计。",
    "clause_cv": "对分句字词数取总体标准差，除以均长。没有有效分句时按一句一单元计算。",
    "unique": "字词去重后的种数除以字词总数。",
    "singletons": "只出现一次的字词数除以全部字词数。",
    "local_unique": "从头每 12 个单元分一段，每段分别算不同单元所占比例，末段也同权。",
    "max_freq": "频次最高的字词出现次数除以字词总数。",
    "sentence_reuse": "每对相邻句共有的字词种数除以两句合计不重复的字词种数，再求平均。没有相邻句时记 0。",
    "head_echo": "每个中文句首取最多 2 个单元，英文取 1 个。句首序列重复次数除以句数。各序列首次出现不计重复。",
    "word_len": "英文词的总字母数除以英文词个数。均长不计单引号。",
    "long_words": "英文词中长度至少为 8 个字符的比例，词内单引号计入此处的长度。",
    "han": "汉字字符数除以正文总字符数。",
    "latin": "英文字母数除以正文总字符数。",
    "digits": "十进制数字字符数除以正文总字符数。",
    "punct": "既非单词字符又非空白的字符占比，可能包括符号或表情。",
    "upper": "大写英文字母数除以英文字母数。",
    "abbr": "匹配至少两个连续大写字母且两端均为单词边界的字符串，取次数。",
    "title_tokens": "小写字母或英文逗号再接空格之后，首字母大写且其余小写的英文串出现次数。",
    "colon": "中英文冒号和分号计数。",
    "exclaim": "中英文感叹号计数。",
    "query": "中英文问号计数。",
    "dots": "至少三个连续英文句号算一组，计组数。",
    "quote": "匹配规范化双引号和中文直角引号，计符号个数。",
    "brackets": "匹配中英文圆括号、方括号和实心方头括号，计符号个数。",
    "dash": "规范化后的短横线个数。",
    "markup": "匹配反引号、星号、下划线、井号、大于号、竖线，计符号个数。",
    "ending": "末尾是句号、问号或感叹号时记 1，允许后接规定的闭合引号或右括号。",
    "punct_run": "指定标点连续重复至少两次算一组，计组数。",
    "self_mark": "匹配模型身份或特定拒绝短语，计出现次数。可能来自引文或讨论。",
    "tech_terms": "计代码式命名模式的命中次数，包括部分下划线、驼峰和带数字的写法。",
    "typo_space": "统计紧靠指定标点之前的空白次数。排版和清洗也可能产生这类空白。",
}
for width in (2, 3, 4):
    TEXT[f"word_repeat{width}"] = (
        f"连续 {width} 个单元为一组，组的重复位置数除以所有有效起点数。允许重叠，每种的首次出现不计重复。"
    )
# The browser payload is hashed byte for byte. A set's iteration order varies across processes.
for name in sorted(text_trace.RATES):
    TEXT[name] = (
        f"按{writing.TEXT_NAMES[name].removeprefix('每百单元').removesuffix('次数')}的规则数不重叠匹配次数。乘以 100 再除以总字词单元数。"
    )


def groups():
    return [
        (
            "文字",
            "writing",
            writing.TEXT_DOMAINS,
            TEXT,
            "沿用中英文正文分析。英文文类补充组也按这些定义测量，食谱读末尾 80 个单元，其余五类读开头 80 个。文本先规范化，匹配用的字词单元和语言模型词元不同。分母为 0 的字词、英文词和字母比例以 1 作分母。词表只表示命中，不表示态度、正确性或意图。",
        ),
        (
            "静态图像",
            "pixels",
            IMAGES,
            image_trace.METHODS,
            "照片先截取中央正方形，缩放到 512×512。微型照片使用原生 32×32 像素。其余静态画面保留整图并把长边缩放到 448。频谱和镜像比较使用各边至多 128 像素的小图，必要时去末行或列使边长为偶数。小轮廓筛选条件为宽 2 至 34、高 3 至 40 像素。图像处理、存储和体裁都能改变读数。",
        ),
        (
            "行为记录",
            "actions",
            ACTIONS,
            event_trace.RULES,
            "位置从第 1 条记录开始，涉及变动时按最后一步定位。接话的联合发生率以全部机会为分母。等待时长、原始记录粒度和缺失步骤都会影响比较。",
        ),
        ("分镜和成片", "motion", {"storyboard", "finished-video"}, media_trace.MOTION, media_trace.CUTS),
        (
            "语音",
            "speech",
            {"speech"},
            media_trace.SOUND,
            media_trace.AUDIO
            + " 活跃帧要求去均值后的能量相对最响帧超过 −40 dB。功率谱使用汉宁窗、512 点变换，每帧保留 257 个频点。",
        ),
        (
            "程序",
            "programs",
            {"python"},
            program_trace.METHODS,
            program_trace.NOTE + " 语法树不可用时所有字段统一记零。",
        ),
    ]


def render():
    entries = groups()
    parts = [
        "# 来源线索的计算方法",
        "",
        "下列 289 项是来源模型可能使用的可观测量。各领域实际列名和顺序见[字段表](data/schema/)。单件作品只选取其中的少数线索。可以按代码列名或中文名称搜索。",
        "",
        "表内数值的意义与支持哪一类来源是两个问题。相同读数在不同材料中可能方向相反。统计对照用训练组拟合，中文计数说明另比较同一对中仅一侧落入同档的次数。两者都不能证明创作事实。[查看单次判断](EVIDENCE_BOARD.md)或[检查训练目标](sft/README.md)。",
        "",
        " · ".join(f"[{label}](#{label})" for label, *_ in entries),
    ]
    for label, program, domains, rules, note in entries:
        columns = {}
        for d in sorted(domains):
            spec = schema(d)
            for key in spec["columns"]:
                columns.setdefault(key, spec["description"][key])
                if columns[key] != spec["description"][key]:
                    raise ValueError("Conflicting feature names")
        if set(columns) != set(rules):
            raise ValueError(f"Incomplete dictionary for {program}")
        parts.extend(
            [
                "",
                f"## {label}",
                "",
                f"{len(columns)} 项。[计算程序](../../src/turingbench/origin/{program}.py)。" + note,
                "",
                "| 列名 | 读数 | 计算方法 |",
                "|---|---|---|",
            ]
        )
        for k in sorted(rules):
            parts.append(f"| `{k}` | {columns[k]} | {rules[k]} |")
    if sum(len(g[3]) for g in entries) != 289:
        raise ValueError("Unexpected total")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    FILE.write_text(render(), encoding="utf8", newline="\n")
