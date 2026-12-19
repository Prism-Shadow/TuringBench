"""Surface and discourse markers for bilingual passages. No prompt, author or filename features."""

from __future__ import annotations

import re
from collections import Counter
from statistics import mean, pstdev

from .samples_text import HAN, clean

TEXT_DOMAINS = {
    "personal-essay",
    "fiction",
    "technical-blog",
    "architecture",
    "copywriting",
    "localization",
    "empathy",
    "banter",
    "context-recall",
    "disagreement",
    "abstract",
    "open-qa",
}
EN_SOCIAL = {"empathy", "banter", "context-recall", "disagreement"}
TOKEN = re.compile(r"[\u3400-\u9fff]|[a-zA-Z]+(?:'[a-zA-Z]+)*|\d+(?:[.,]\d+)*")
SENT = re.compile(r"(?<=[。！？!?；;])|(?<=[.])(?:\s+|$)")
COMMA = re.compile(r"[,，;；:：、]+")
WORD = re.compile(r"[a-zA-Z]+(?:'[A-Za-z]+)*")
TEXT_NAMES = {
    "chars": "正文字符数",
    "units": "汉字、英文词和数值的总数",
    "sentences": "停顿句数",
    "sent_mean": "平均句长（词或字）",
    "sent_cv": "句长变异系数",
    "sent_range": "最长句与最短句长度差",
    "clause_cv": "分句长度变异系数",
    "clause_mean": "平均分句长度",
    "unique": "不同单元占比",
    "local_unique": "局部词字多样性",
    "singletons": "只出现一次的单元占比",
    "word_repeat2": "重复二元组比例",
    "word_repeat3": "重复三元组比例",
    "word_repeat4": "重复四元组比例",
    "sentence_reuse": "相邻句词字集合重合度",
    "head_echo": "相同句首重复比例",
    "max_freq": "最常见词字占比",
    "word_len": "英文字母词平均长度",
    "long_words": "不少于八个字母的英文词占比",
    "latin": "英文字母占比",
    "han": "汉字占比",
    "digits": "数字字符占比",
    "number_phrases": "每百单元数值表达次数",
    "upper": "大写字母占英文字母比例",
    "abbr": "全大写缩写次数",
    "title_tokens": "句中大写首字母词次数",
    "punct": "标点字符占比",
    "comma": "每百单元逗号次数",
    "colon": "冒号和分号次数",
    "exclaim": "感叹号次数",
    "query": "问号次数",
    "dots": "省略号次数",
    "quote": "引号次数",
    "brackets": "括号次数",
    "dash": "连字符次数",
    "markup": "常见标记符号次数",
    "ending": "以句末标点收尾",
    "punct_run": "连续重复标点组数",
    "contraction": "每百单元英文缩约形式次数",
    "first": "每百单元第一人称次数",
    "second": "每百单元第二人称次数",
    "third": "每百单元第三人称次数",
    "collective": "每百单元集体人称次数",
    "coord": "每百单元并列连接词次数",
    "opposition": "每百单元转折词次数",
    "reason": "每百单元因果连接词次数",
    "hedge": "每百单元不确定措辞次数",
    "emphasis": "每百单元强化语气词次数",
    "condition": "每百单元条件词次数",
    "time_words": "每百单元时间词次数",
    "demonstrative": "每百单元指示词次数",
    "specific": "每百单元举例标记次数",
    "conclusion": "每百单元总结标记次数",
    "advice": "每百单元建议用语次数",
    "affect": "每百单元情绪词次数",
    "sense": "每百单元感官或动作词次数",
    "self_mark": "自报模型身份的短语次数",
    "generic": "每百单元通用评价短语次数",
    "filler": "每百单元口语填充词次数",
    "refusal": "每百单元否定或拒绝措辞次数",
    "apology": "每百单元致歉或安慰短语次数",
    "humor": "每百单元笑声标记次数",
    "tech_terms": "代码式标识符次数",
    "typo_space": "标点前空格次数",
    "modal_zh": "每百单元中文语气字次数",
    "structure": "每百单元篇章过渡语次数",
    "rhetoric": "每百单元成对关联词结构次数",
}
TERMS = {
    "first": (r"i|me|my|mine|myself", "我|本人|自己"),
    "second": (r"you|your|yours|yourself|yourselves", "你|您"),
    "third": (r"he|she|him|her|his|hers|they|them|their|it|its", "他|她|它|对方"),
    "collective": (r"we|us|our|ours|ourselves", "我们|咱们|大家"),
    "coord": (r"and|or|also|plus|as well as", "同时|而且|并且|以及|还有|也|又"),
    "opposition": (
        r"but|however|though|although|instead|nevertheless|yet|whereas",
        "但是|不过|然而|尽管|而是|虽然|却|可是|但",
    ),
    "reason": (
        r"because|since|thus|therefore|consequently|hence|as a result|so that",
        "因为|所以|因此|从而|于是|导致|由此|由于",
    ),
    "hedge": (
        r"might|may|possibly|probably|seem(?:s|ed)?|perhaps|maybe|suppose|likely",
        "可能|大概|也许|或许|似乎|感觉|好像|估计",
    ),
    "emphasis": (
        r"very|really|absolutely|incredibly|clearly|definitely|indeed|totally|truly|even",
        "真的|非常|特别|完全|简直|绝对|尤其|十分|太|很",
    ),
    "condition": (
        r"if|unless|otherwise|whenever|provided that|except|whether",
        "如果|只要|要是|否则|除非|一旦|即使|倘若|若|当",
    ),
    "time_words": (
        r"once|now|last|yesterday|tomorrow|today|later|night|minute|hour|morning|then|soon|years?",
        "早上|曾经|刚才|当时|去年|早晨|夜里|晚上|那天|今天|昨天|明天|后来|小时|分钟|现在|年|月|日",
    ),
    "demonstrative": (
        r"this|that|these|those|here|there|which",
        "这些|那个|这样|那样|这里|那里|这种|这个|此时|其中|这|那",
    ),
    "specific": (
        r"for example|for instance|such as|e\.g\.|consider|example|specifically",
        "比如|譬如|例如|举例|具体来说|具体而言|以.+?为例",
    ),
    "conclusion": (
        r"in short|in sum|in conclusion|overall|ultimately|to sum up|in summary|all in all",
        "总之|综上所述|总体而言|总的来说|归根结底|由此可见|说到底|最终",
    ),
    "advice": (
        r"should|you could|have you tried|why don't you|you can|i suggest|you need to|recommend|make sure",
        "建议|应该|可以试试|你可以|要不|最好|不妨|记得|试着|一定要",
    ),
    "affect": (
        r"happy|sad|hate|love|worr(?:y|ied)|afraid|sorry|upset|feel|feeling|emotions?|angry|terrible|tough|excited",
        "高兴|开心|伤心|难过|心情|喜欢|害怕|焦虑|担心|生气|快乐|太棒|爱|恨",
    ),
    "sense": (
        r"saw|see|heard|hear|walk(?:ed)?|smell(?:ed)?|touch(?:ed)?|sound(?:ed)?|stood|hands?|face|eyes?|said|asked|look(?:ed)?|turned",
        "看见|听见|闻到|眼睛|声音|走|说|问|看|听|手|脸|转身|站|坐|跑|笑",
    ),
    "generic": (
        r"important|essential|crucial|significant|effective|innovative|excellent|highly|unique|amazing|powerful|seamless|great|perfect|various|key role",
        "至关重要|不容忽视|重要|独特|有效|高效|极具|完美|精致|百搭|时尚|轻松|优雅|舒适|打造|彰显|提升|呈现|展现",
    ),
    "filler": (
        r"oh|wow|well|uh|um|yeah|okay|ok|hey|hmm|ah|kinda|gonna|wanna|yep|nah|oops|anyway",
        "哎呀|哎哟|嗯|哦|哎|唉|喂|哈哈|嘿嘿|额|啊|哇|呃|咋|嘛|啦",
    ),
    "refusal": (
        r"no|never|not|cannot|can't|isn't|shouldn't|won't|don't|disagree|refuse|rather not|unfortunately",
        "不行|不是|不同意|不可能|不要|不想|不太|算了|没有|拒绝|不|没|别",
    ),
    "apology": (
        r"sorry|apologize|can imagine|i understand|that sounds|that must|that's hard|i hope|here for you",
        "抱歉|对不起|理解你|我懂|能体会|希望你|别担心|加油|没事的|心疼|抱抱|辛苦了",
    ),
    "humor": (r"lol|lmao|haha+|ha ha|hehe|hahaha+", "哈{2,}|嘿{2,}|笑死|233+|笑哭|笑喷"),
    "structure": (
        r"firstly|secondly|in addition|furthermore|additionally|finally|moreover|on the other hand|notably|in fact",
        "首先|其次|最后|此外|值得注意|与此同时|另一方面|实际上|不仅如此",
    ),
    "rhetoric": (
        r"not only.{0,60}but|either.{0,45}or|both.{0,45}and",
        "不仅.{0,28}(?:而且|还|更)|不是.{0,26}而是|既.{0,20}又|无论.{0,25}都",
    ),
}
RULES = {k: re.compile(r"\b(?:" + a + r")\b|(?:" + b + ")", re.I) for k, (a, b) in TERMS.items()}
SELF = re.compile(
    r"\b(?:as an? (?:ai|language model)|i am an? ai|i'm an? ai|i cannot provide)\b|作为(?:一个|一名)?(?:人工智能|AI|语言模型)|我是(?:一个)?(?:人工智能|语言模型)",
    re.I,
)
END = re.compile(r"""[。！？.!?][」』"')）]*$""")
LITERAL = re.compile(r"\b(?:[A-Za-z]+_[a-zA-Z0-9_]+|[a-z]+[A-Z][a-zA-Z]+|[A-Za-z]{2,}\d+)\b")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
PUNCT = re.compile(r"[^\w\s]")
HAN_STOP = set(
    "的了是你我他她它和也就在有着那这不都一啊呀吗嘛好到个么呢还说没想能要会对吧再做就是得得真但可又这个可以让被去所能"
)
STOP = set(
    (
        "the a an to in of are am is was were will with at i you we he she it and or as my his her that "
        "they their this so how very not of but for from your do does did be about would there if what no "
        "have has just need some me can get on really could been they than only all don't i'm it's had"
    ).split()
)


def text_language(text):
    return "zh" if len(HAN.findall(text)) >= max(2, len(WORD.findall(text)) * 0.8) else "en"


def content(text):
    """A deliberately simple content-overlap proxy, never a semantic entailment test."""
    vals = {w.lower() for w in WORD.findall(text) if len(w) > 2} - STOP
    vals |= set(NUMBER.findall(text))
    for part in re.findall(r"[\u3400-\u9fff]+", text):
        vals |= {part[i : i + 2] for i in range(len(part) - 1) if not set(part[i : i + 2]) <= HAN_STOP}
    return vals


def features(source):
    text = clean(source)
    if not text or len(text) > 20000:
        raise ValueError("Use a nonempty passage up to 20,000 characters")
    units = TOKEN.findall(text.lower())
    n, chars = max(len(units), 1), len(text)
    words = WORD.findall(text)
    letters = "".join(words).replace("'", "")
    freq = Counter(units)
    sentences = [TOKEN.findall(s.lower()) for s in SENT.split(text)]
    sentences = [s for s in sentences if s] or [[]]
    clauses = [len(TOKEN.findall(s)) for s in COMMA.split(SENT.sub(",", text))]
    clauses = [v for v in clauses if v] or [1]
    lengths = list(map(len, sentences))
    local = [len(set(units[i : i + 12])) / len(units[i : i + 12]) for i in range(0, len(units), 12)]

    def repetition(k):
        size = len(units) - k + 1
        return (1 - len({tuple(units[i : i + k]) for i in range(size)}) / size) if size > 0 else 0

    sent_overlap = [
        len(set(a) & set(b)) / max(1, len(set(a) | set(b))) for a, b in zip(sentences, sentences[1:])
    ]
    head_len = 2 if text_language(text) == "zh" else 1
    primary = {tuple(s[:head_len]) for s in sentences}

    def count(pattern):
        return len(re.findall(pattern, text))

    d = dict(
        chars=chars,
        units=len(units),
        sentences=len(sentences),
        sent_mean=mean(lengths),
        sent_cv=pstdev(lengths) / max(1, mean(lengths)),
        sent_range=max(lengths) - min(lengths),
        clause_cv=pstdev(clauses) / mean(clauses),
        clause_mean=mean(clauses),
        unique=len(freq) / n,
        singletons=sum(v == 1 for v in freq.values()) / n,
        word_repeat2=repetition(2),
        word_repeat3=repetition(3),
        word_repeat4=repetition(4),
        sentence_reuse=mean(sent_overlap or [0]),
        head_echo=1 - len(primary) / len(sentences),
        local_unique=mean(local or [0]),
        max_freq=max(freq.values(), default=0) / n,
        word_len=len(letters) / max(1, len(words)),
        long_words=sum(len(w) >= 8 for w in words) / max(1, len(words)),
        latin=len(letters) / chars,
        han=len(HAN.findall(text)) / chars,
        digits=count(r"\d") / chars,
        number_phrases=100 * len(NUMBER.findall(text)) / n,
        upper=sum(c.isupper() for c in letters) / max(1, len(letters)),
        abbr=count(r"\b[A-Z]{2,}\b"),
        title_tokens=count(r"(?<=[a-z,] )[A-Z][a-z]+"),
        punct=len(PUNCT.findall(text)) / chars,
        comma=100 * count("[,，、]") / n,
        colon=count("[;；:：]"),
        exclaim=count("[!！]"),
        query=count("[?？]"),
        dots=count(r"\.{3,}"),
        quote=count(r"""["「」『』]"""),
        brackets=count(r"[()（）【】\[\]]"),
        dash=text.count("-"),
        markup=count(r"[\x60*_#>|]"),
        ending=int(bool(END.search(text))),
        punct_run=count(r"([!?。！？,.，~～])\1+"),
        contraction=100 * count(r"(?i)\b\w+'(?:s|re|t|m|ll|ve|d)\b") / n,
        self_mark=len(SELF.findall(text)),
        tech_terms=len(LITERAL.findall(text)),
        typo_space=count(r"\s[。！？；，、,.:!?;]"),
        modal_zh=100 * count("[啊吗呀呢吧啦呗哦嘛哈呐哇]") / n,
    )
    for k, rule in RULES.items():
        d[k] = 100 * len(rule.findall(text)) / n
    return {k: round(float(v), 7) for k, v in d.items()}


def prefix(text, units):
    matches = list(TOKEN.finditer(text))
    if len(matches) <= units:
        return text
    return text[: matches[units - 1].end()]


def stripped(text):
    return clean(PUNCT.sub(" ", text).lower().replace("_", " "))
