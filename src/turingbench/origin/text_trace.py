"""Reconstruct the observed value independently, with bounded local highlights for a reader.

Offsets count Python Unicode code points in the normalized input. This code runs only after scoring.
Never feed the matches, their text, a pairing key or a source label back into the model.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from statistics import mean, pstdev

from . import writing as w

LIMIT = 3
RADIUS = 13
VISIBLE = 30
LOCATION = "位置按规范化正文从 1 开始。空白、引号、破折号和省略号等可能已统一。"
REGEX = {
    "abbr": re.compile(r"\b[A-Z]{2,}\b"),
    "title_tokens": re.compile(r"(?<=[a-z,] )[A-Z][a-z]+"),
    "punct": w.PUNCT,
    "comma": re.compile("[,，、]"),
    "colon": re.compile("[;；:：]"),
    "exclaim": re.compile("[!！]"),
    "query": re.compile("[?？]"),
    "dots": re.compile(r"\.{3,}"),
    "quote": re.compile('["「」『』]'),
    "brackets": re.compile(r"[()（）【】\[\]]"),
    "dash": re.compile("-"),
    "markup": re.compile(r"[\x60*_#>|]"),
    "ending": w.END,
    "punct_run": re.compile(r"([!?。！？,.，~～])\1+"),
    "contraction": re.compile(r"\b\w+'(?:s|re|t|m|ll|ve|d)\b", re.I),
    "self_mark": w.SELF,
    "tech_terms": w.LITERAL,
    "typo_space": re.compile(r"\s[。！？；，、,.:!?;]"),
    "modal_zh": re.compile("[啊吗呀呢吧啦呗哦嘛哈呐哇]"),
    "han": w.HAN,
    "digits": re.compile(r"\d"),
    "latin": re.compile("[a-zA-Z]"),
    "upper": re.compile("[A-Z]"),
    "number_phrases": w.NUMBER,
    **w.RULES,
}
RATES = {"modal_zh", "contraction", "comma", "number_phrases", *w.RULES}
TIPS = {
    "ending": "句末标点可能由摘录的边界或排版决定。",
    "dots": "中文省略号会展开为三个英文句点。连续三个及以上的句点算一组。",
    "dash": "破折号和部分连字符已统一。数字范围和英文复合词也会出现连字符。",
    "title_tokens": "仅检查小写字母或逗号、空格之后的英文首字母大写词，不判定是否是专有名词。",
    "abbr": "只看有单词边界的全大写字母串，至少两个字母。",
    "typo_space": "标点前的空格受规范化规则影响，不能据此认定有错字。",
    "punct": "按字面符号计数，排版、公式和部分图形字符也可能计入。",
    "self_mark": "引用他人回答、写作示例或讨论模型时也可能提到这些词。",
    "tech_terms": "这里只找代码式拼写。这个数不能说明术语合适或技术方案可行。",
    "number_phrases": "同一个数字在不同写法下可能分成多段。未判断数值是否正确。",
    "punct_run": "同一个指定标点连续出现至少两次才算一组。",
    "quote": "统计规范化双引号和中文直角引号，不计算配对关系。",
    "modal_zh": "逐字匹配，姓名、引语或词语中的同一汉字也会计入。",
}


def intervals(regex, text):
    pos = 0
    for hit in regex.finditer(text):
        yield pos, hit.start()
        pos = hit.end()
    yield pos, len(text)


def snippet(text, start, end):
    if not 0 <= start < end <= len(text):
        raise ValueError("Untraceable normalized span")
    stop = min(end, start + VISIBLE)
    return dict(
        start=start + 1,
        end=end,
        before=("…" if start > RADIUS else "") + text[max(0, start - RADIUS) : start],
        excerpt=text[start:stop],
        after="…" if stop < end else text[end : end + RADIUS] + ("…" if len(text) > end + RADIUS else ""),
        truncated=stop < end,
    )


def token_spans(text):
    lowered = text.lower()
    if len(lowered) == len(text):
        return [(m.group(), m.start(), m.end()) for m in w.TOKEN.finditer(lowered)]
    mapping = [i for i, t in enumerate(text) for _ in t.lower()]
    if len(mapping) != len(lowered):
        raise ValueError("Cannot align expanded lower case")
    return [(m.group(), mapping[m.start()], mapping[m.end() - 1] + 1) for m in w.TOKEN.finditer(lowered)]


class Trace:
    def __init__(self, source):
        self.text = w.clean(source)
        if not self.text or len(self.text) > 20000:
            raise ValueError("Expected an accepted text window")
        self.units = token_spans(self.text)
        self.n = max(1, len(self.units))
        self.words = [m.span() for m in w.WORD.finditer(self.text)]
        self.freq = Counter(v[0] for v in self.units)

    def partition(self, clauses):
        out = []
        for a, b in intervals(w.SENT, self.text):
            s = self.text[a:b]
            if clauses:
                for l, r in intervals(w.COMMA, s):
                    vals = w.TOKEN.findall(s[l:r])
                    if vals:
                        out.append((a + l, a + r, vals))
            else:
                vals = w.TOKEN.findall(s.lower())
                if vals:
                    out.append((a, b, vals))
        return out

    def inspect(self, key, observed=None):
        value, rule, tip, spans = self._read(key)
        rounded = round(float(value), 7)
        if observed is not None and not math.isclose(rounded, observed, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Text trace does not reproduce {key}")
        examples = []
        for span in dict.fromkeys(spans):
            if len(examples) >= LIMIT:
                break
            examples.append(snippet(self.text, *span))
        return dict(key=key, value=rounded, calculation=rule, qualification=tip, locations=examples)

    def _read(self, key):
        t = self.text
        units = self.units
        n = self.n
        total = len(t)
        letters = sum(b - a - t[a:b].count("'") for a, b in self.words)
        if key in REGEX:
            hits = [m.span() for m in REGEX[key].finditer(t)]
            k = len(hits)
            tip = TIPS.get(
                key,
                "按字面匹配。词表会漏掉其他说法，引语和否定也可能命中。"
                if key in w.RULES
                else "符号和用字也可能来自稿件格式、语种或录入习惯。",
            )
            if key in RATES:
                return 100 * k / n, f"命中 {k} 次。每百单元次数为 100 × {k} ÷ {n}。", tip, hits
            if key in ("han", "latin", "digits", "punct"):
                return k / total, f"共 {total} 个字符，其中命中 {k} 个，占比为 {k} ÷ {total}。", tip, hits
            if key == "upper":
                return (
                    k / max(1, letters),
                    f"{letters} 个英文字母中有 {k} 个大写。没有英文字母时记为 0。",
                    tip,
                    hits,
                )
            if key == "ending":
                return (
                    k,
                    ("末尾与收尾规则匹配，记为 1。" if k else "末尾未匹配收尾规则，记为 0。"),
                    tip,
                    hits or [(total - 1, total)],
                )
            return k, f"在规范化正文中匹配 {k} 次，直接用次数。", tip, hits
        if key == "chars":
            return (
                total,
                f"规范化后有 {total} 个字符，包含标点和保留的空格。",
                "样本边界和空白处理会影响长度。",
                [],
            )
        if key == "units":
            return (
                len(units),
                f"实际找到 {len(units)} 个汉字、英文词和数值单元。",
                "这里不用语言模型的分词，中文每个汉字单计。",
                [q[1:] for q in units[:3]],
            )
        if key in ("long_words", "word_len"):
            d = len(self.words)
            extended = [(a, b) for a, b in self.words if b - a >= 8]
            tip = "英文词可以含一个内部单引号，没有英文词时记为 0。"
            if key == "long_words":
                return (
                    len(extended) / max(1, d),
                    f"{d} 个英文词中，{len(extended)} 个长度至少为 8，长度含词内单引号。",
                    tip,
                    extended,
                )
            return (
                letters / max(1, d),
                f"{letters} 个英文字母分布在 {d} 个英文词里。均长不计单引号。",
                tip,
                self.words,
            )
        if key.startswith(("sent_", "clause_")) or key in ("sentences", "sentence_reuse", "head_echo"):
            return self.sentences(key)
        if key == "local_unique":
            parts = [units[i : i + 12] for i in range(0, len(units), 12)]
            rates = [len({s[0] for s in p}) / len(p) for p in parts]
            spans = [(p[0][1], p[-1][2]) for p in parts]
            return (
                mean(rates or [0]),
                f"从首个单元起每 12 个分一段。{len(parts)} 段的不同单元占比分别计算后等权平均。",
                "末段即使很短，也和完整的段落权重相同。",
                spans,
            )
        if key.startswith("word_repeat") and key in w.TEXT_NAMES:
            length = int(key[-1])
            size = max(0, len(units) - length + 1)
            phrases = [tuple(x[0] for x in units[i : i + length]) for i in range(size)]
            freq = Counter(phrases)
            winner, count = freq.most_common(1)[0] if freq else (None, 0)
            spans = [
                (units[i][1], units[i + length - 1][2])
                for i, p in enumerate(phrases)
                if p == winner and count > 1
            ]
            rule = f"连续 {length} 个单元为一组，共 {size} 个起点。去重后剩 {len(freq)} 组，重复位置数为 {size - len(freq)}。"
            tip = "同组首次出现不算重复。忽略大小写与标点，允许重叠。显示频次最高的一组及其出现位置。"
            return (1 - len(freq) / size if size else 0), rule, tip, spans
        if key in ("unique", "max_freq", "singletons"):
            tip = "中文按单个汉字计数。短文和专名集中出现都可能改变这个比例。"
            if key == "unique":
                k = len(self.freq)
                return (
                    k / n,
                    f"{len(units)} 个单元去重后有 {k} 种。用 {k} ÷ {n}。",
                    tip,
                    [p[1:] for p in units[:3]],
                )
            if key == "max_freq":
                most, k = self.freq.most_common(1)[0] if self.freq else (None, 0)
                return (
                    k / n,
                    f"出现最多的单元占 {k} ÷ {n}。并列时举首次出现的一种。",
                    tip,
                    [p[1:] for p in units if p[0] == most],
                )
            singles = [p[1:] for p in units if self.freq[p[0]] == 1]
            return (
                len(singles) / n,
                f"只出现一次的有 {len(singles)} 个。用 {len(singles)} ÷ {n}。",
                tip,
                singles,
            )
        raise KeyError(key)

    def sentences(self, key):
        clauses = key.startswith("clause_")
        blocks = self.partition(clauses)
        counts = [len(p[2]) for p in blocks] or [int(clauses)]
        spans = [q[:2] for q in blocks]
        term = "分句" if clauses else "句"
        desc = (
            f"找到 {len(blocks)} 个有效{term}，"
            if blocks
            else f"没有可计数的{term}，采用一个长度为 {counts[0]} 的占位{term}，"
        )
        note = "按停顿标记切分。引号、缩写或小数点都可能影响分句。"
        records = (
            [min(blocks, key=lambda z: len(z[2]))[:2], max(blocks, key=lambda z: len(z[2]))[:2]]
            if blocks
            else []
        )
        if key == "sentences":
            return len(counts), desc + f"计算值为 {len(counts)}。", note, spans
        if key == "sent_range":
            return (
                max(counts) - min(counts),
                desc + f"最长 {max(counts)}，最短 {min(counts)}，单位为字词。",
                note,
                records,
            )
        if key.endswith("_mean"):
            return mean(counts), desc + f"总长 {sum(counts)} 个单元，除以 {len(counts)}。", note, records
        if key.endswith("_cv"):
            sd = pstdev(counts)
            denom = max(1, mean(counts))
            return (
                sd / denom,
                desc + f"长度总体标准差 {sd:.5g}，除以均长 {denom:.5g}，分母至少为 1。",
                note,
                records,
            )
        if key == "head_echo":
            size = 2 if w.text_language(self.text) == "zh" else 1
            heads = [tuple(p[2][:size]) for p in blocks] or [()]
            sample, c = Counter(heads).most_common(1)[0]
            seen = [r for r, s in zip(spans, heads) if s == sample and c > 1]
            return (
                1 - len(set(heads)) / len(heads),
                desc
                + f"取每句开头至多 {size} 个单元，共有 {len(set(heads))} 种句首。每种的首次出现不计重复。",
                "并列句、人物名和反复修辞也会形成相同开头。",
                seen,
            )
        if key == "sentence_reuse":
            scores = []
            for a, b in zip(blocks, blocks[1:]):
                left, right = set(a[2]), set(b[2])
                scores.append(len(left & right) / len(left | right))
            pivot = scores.index(max(scores)) if scores else 0
            return (
                mean(scores or [0]),
                desc + f"有 {len(scores)} 对相邻句。每对用共有单元种数除以合计种数，再取均值。",
                "没有相邻句时记为 0。例句取重合度最高的一对。",
                spans[pivot : pivot + 2] if scores else [],
            )
        raise KeyError(key)


def attach(text, facts):
    trace = Trace(text)
    for item in facts.values():
        item["trace"] = trace.inspect(item["key"], item["value"])
