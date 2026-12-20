"""Observable, source-blind characteristics with training-only reference frequencies."""

from __future__ import annotations

import re
import statistics
from collections import Counter

import numpy as np
from core import EN, HAN, normalize, require, sha, size, uid

# None of these metrics uses document length as a stand-alone predictor.
FEATURES = [
    ("sentence", "平均句长", "每句汉字或单词数"),
    ("variability", "句长变异系数", "句长标准差除以平均句长"),
    ("paragraph", "平均段长", "每段汉字或单词数"),
    ("para_spread", "段长变异系数", "段长标准差除以平均段长"),
    ("long", "长句占比", "至少45个汉字或28个单词的句子百分比"),
    ("short", "短句占比", "不超过10个汉字或7个单词的句子百分比"),
    ("single", "单句段占比", "只有一句的段落百分比"),
    ("comma", "每千单位逗号数", "中文或英文逗号"),
    ("colon", "每千单位冒号数", "冒号与分号"),
    ("bracket", "每千单位括号数", "左括号或左方括号"),
    ("quotes", "每千单位引号数", "双引号及直角引号"),
    ("questions", "每千单位问叹号数", "问号和感叹号"),
    ("digits", "每千单位数字数", "阿拉伯数字字符"),
    ("dash", "每千单位破折号数", "长破折号或双连字符"),
    ("self", "每千单位第一人称数", "第一人称代词出现次数"),
    ("you", "每千单位第二人称数", "第二人称代词出现次数"),
    ("link", "每千单位衔接词数", "预先列明的关联表达次数"),
    ("hedge", "每千单位情态词数", "预先列明的可能性表达次数"),
    ("multi", "每千单位修饰词数", "预先列明的强度修饰词次数"),
    ("lex", "局部词汇多样率", "每64个汉字或词内不同单位的平均百分比"),
    ("bigram", "局部二元重复率", "每96个单位内重复相邻二元组的平均百分比"),
    ("trigram", "局部三元重复率", "每160个单位内重复相邻三元组的平均百分比"),
    ("open", "句首重复率", "重复出现的句首两字或首词百分比"),
    ("start", "相同段首占比", "重复出现的段首两字或首词百分比"),
    ("punct", "每千单位标点数", "句内及句末主要标点字符数"),
]
NAMES = {k: n for k, n, _ in FEATURES}
KEYS = tuple(NAMES)
PATTERNS = {
    "comma": r"[,，]",
    "colon": r"[:：;；]",
    "bracket": r"[（(【\[]",
    "quotes": r'["「」『』]',
    "questions": r"[?？!！]",
    "digits": r"[0-9]",
    "dash": r"—|--",
    "punct": r"[,，.。?!！？;；:：、]",
}
ZH = {
    "self": r"我(?:们)?|咱(?:们)?|本人",
    "you": r"你(?:们)?|您(?:们)?",
    "link": r"首先|最后|其次|此外|同时|因此|例如|然而|总之|综上|不仅|而且|但是|所以|于是|接着|换句话说|事实上|值得注意",
    "hedge": r"可能|也许|大概|或许|似乎|恐怕|未必|想必|好像|往往|通常|一般来说",
    "multi": r"非常|极其|尤为|十分|相当|显著|格外|特别|尤其|极大|大大|至关重要|极为",
}
ENGLISH = {
    "self": r"i|me|my|we|us|ours?|mine|myself|ourselves",
    "you": r"you|yours?|yourself|yourselves",
    "link": r"first(?:ly)?|second(?:ly)?|finally|also|furthermore|in addition|therefore|however|moreover|hence|for (?:instance|example)|in (?:conclusion|summary)|consequently|thus|although|instead",
    "hedge": r"might|may|could|perhaps|seems?|probably|typically|usually|generally|likely|often|possibly|potentially",
    "multi": r"very|particularly|greatly|extremely|significantly|especially|substantially|crucial|key|highly|vital|essential|incredibly",
}


def language(text):
    return "zh" if size(text, "zh") > max(5, size(text, "en") * 0.6) else "en"


def span(text, a, b, width=26):
    lo = max(0, a - width)
    hi = min(len(text), b + width)
    return dict(start=lo, end=hi, quote=text[lo:hi], match_start=a, match_end=b)


def segments(text, lang):
    output = []
    for para in re.finditer(r"[^\n]+", text):
        cells = []
        for part in re.finditer(r'.+?(?:[。？！!?]+[”"）\']*|(?<!\d)\.+(?=\s|$)|\.(?=\s|$)|$)', para[0]):
            s = part[0].strip()
            terms = [u.casefold() for u in (HAN if lang == "zh" else EN).findall(s)]
            if not terms:
                continue
            a = para.start() + part.start() + len(part[0]) - len(part[0].lstrip())
            cells.append((a, a + len(s), len(terms), "".join(terms[: 2 if lang == "zh" else 1])))
        if cells:
            output.append((para.start(), para.end(), sum(c[2] for c in cells), cells))
    return output


def variation(a):
    return statistics.pstdev(a) / max(0.01, statistics.mean(a))


def local_repeat(tokens, n, length):
    scores = []
    for i in range(0, len(tokens), length):
        chunk = tokens[i : i + length]
        if len(chunk) < length * 0.6 and scores:
            break
        total = len(chunk) + 1 - n
        if total <= 0:
            continue
        scores.append(1 - len({tuple(chunk[k : k + n]) for k in range(total)}) / total)
    return 100 * statistics.mean(scores) if scores else 0.0


def extract(text, lang, with_spans=False):
    require(text == normalize(text), "Input must be normalized first")
    paras = segments(text, lang)
    sentences = [r for p in paras for r in p[3]]
    require(sentences, "empty article")
    zh = lang == "zh"
    tokens = [s.casefold() for s in (HAN if zh else EN).findall(text)]
    n = len(tokens)
    gaps = [s[2] for s in sentences]
    lens = [p[2] for p in paras]
    long = 45 if zh else 28
    short = 10 if zh else 7

    def pct(flags):
        return 100 * statistics.mean(flags)

    f = dict(
        sentence=statistics.mean(gaps),
        variability=variation(gaps),
        paragraph=statistics.mean(lens),
        para_spread=variation(lens),
        long=pct([g >= long for g in gaps]),
        short=pct([g <= short for g in gaps]),
        single=pct([len(p[3]) == 1 for p in paras]),
        lex=100 - local_repeat(tokens, 1, 64),
        bigram=local_repeat(tokens, 2, 96),
        trigram=local_repeat(tokens, 3, 160),
        open=100 * (1 - len({s[3] for s in sentences}) / len(sentences)),
        start=100 * (1 - len({p[3][0][3] for p in paras}) / len(paras)),
    )
    refs = {}
    expressions = {**PATTERNS, **(ZH if zh else {k: r"\b(?:" + v + r")\b" for k, v in ENGLISH.items()})}
    for k, pattern in expressions.items():
        occur = list(re.finditer(pattern, text, re.I))
        f[k] = len(occur) * 1000 / n
        if with_spans:
            refs[k] = dict(count=len(occur), examples=[span(text, *hit.span()) for hit in occur[:2]])
    if with_spans:
        for k in (
            "long",
            "short",
            "variability",
            "sentence",
            "paragraph",
            "para_spread",
            "single",
            "open",
            "start",
        ):
            items = paras if k in ("paragraph", "para_spread", "single", "start") else sentences
            if k == "short":
                show = [s for s in items if s[2] <= short][:2]
            elif k == "long":
                show = [s for s in items if s[2] >= long][:2]
            elif k == "single":
                show = [q for q in items if len(q[3]) == 1][:2]
            elif k in ("open", "start"):
                key = lambda s: s[3] if k == "open" else s[3][0][3]
                counts = Counter(map(key, items))
                show = [q for q in items if counts[key(q)] > 1][:2]
            else:
                show = [min(items, key=lambda s: s[2]), max(items, key=lambda s: s[2])]
            refs[k] = dict(
                count=len(items), examples=[span(text, q[0], min(q[0] + 65, q[1]), 0) for q in show]
            )
        for k, j in [("bigram", 2), ("trigram", 3), ("lex", 1)]:
            width = {1: 64, 2: 96, 3: 160}[j]
            sample = tokens[:width]
            top, rep = Counter(tuple(sample[i : i + j]) for i in range(len(sample) - j + 1)).most_common(1)[0]
            occurrences = [i for i in range(len(sample) - j + 1) if tuple(sample[i : i + j]) == top]
            positions = list((HAN if zh else EN).finditer(text))
            refs[k] = dict(
                first_window_size=len(sample),
                most_common=top,
                frequency=rep,
                examples=[
                    span(text, positions[i].start(), positions[i + j - 1].end(), 9) for i in occurrences[:2]
                ],
            )
    return {k: round(float(f[k]), 3) for k in KEYS}, refs


def fold(group):
    return int(uid("evidence-oof", group)[:7], 16) % 5


def weighted_quantile(x, w, probs):
    order = np.argsort(x, kind="stable")
    x = x[order]
    cumul = np.cumsum(w[order])
    return x[np.searchsorted(cumul, cumul[-1] * np.array(probs))]


def fit(records, metrics):
    """A single source has weight 1 on each side, regardless of its number of drafts."""
    from sklearn.linear_model import LogisticRegression

    require(records and all(r["split"] == "train" for r in records), "References use training sources only")
    models = {}
    for lang in ("zh", "en"):
        examples = [x for x in records if x["lang"] == lang]
        multiplicity = Counter((r["source_id"], r["y"]) for r in examples)
        count = len({x["source_id"] for x in examples})
        require(count >= 8 and len(multiplicity) == 2 * count, "Each source must have both labels")
        y = np.array([s["y"] for s in examples])
        X = np.array([[metrics[s["id"]][k] for k in KEYS] for s in examples])
        w = np.array([1 / multiplicity[s["source_id"], s["y"]] for s in examples])
        features = {}
        Z = np.empty_like(X)
        for j, k in enumerate(KEYS):
            x = X[:, j]
            cuts = sorted(set(weighted_quantile(x, w, [0.2, 0.4, 0.6, 0.8])) - {float(max(x))})
            bucket = np.searchsorted(cuts, x, side="left")
            stats = []
            for b in range(len(cuts) + 1):
                totals = [float(np.sum(w[(bucket == b) & (y == v)])) for v in (0, 1)]
                p = (totals[1] + 3) / (sum(totals) + 6)
                stats.append(dict(human=round(totals[0], 4), ai=round(totals[1], 4), fraction=round(p, 6)))
            mu = float(np.average(x, weights=w))
            scale = max(0.001, float(np.average((x - mu) ** 2, weights=w) ** 0.5))
            features[k] = dict(mu=mu, sd=scale, cuts=[float(q) for q in cuts], bins=stats)
            Z[:, j] = np.clip((x - mu) / scale, -3.0, 3.0)
        clf = LogisticRegression(C=0.35, max_iter=500).fit(Z, y, sample_weight=w)
        model = dict(
            source_count=count,
            features=features,
            coefficients=clf.coef_[0].tolist(),
            intercept=float(clf.intercept_[0]),
            training_groups=sorted({s["group"] for s in examples}),
        )
        model["reference_id"] = sha(str(sorted(s["id"] for s in examples)))[:16]
        models[lang] = model
    return models


def evidence(model, x):
    rows = []
    logit = model["intercept"]
    for k, w in zip(KEYS, model["coefficients"]):
        meta = model["features"][k]
        z = max(-3.0, min(3.0, (x[k] - meta["mu"]) / meta["sd"]))
        delta = z * w
        logit += delta
        i = int(np.searchsorted(meta["cuts"], x[k]))
        stats = meta["bins"][i]
        if stats["human"] + stats["ai"] < 8:
            continue
        rows.append(
            dict(
                key=k,
                metric=NAMES[k],
                value=x[k],
                low=meta["cuts"][i - 1] if i > 0 else None,
                high=meta["cuts"][i] if i < len(meta["cuts"]) else None,
                percent=round(stats["fraction"] * 100),
                **stats,
            )
        )
    ranked = sorted(rows, key=lambda e: (-abs(e["percent"] - 50), e["key"]))
    main = ranked[0]
    opposite = [r for r in ranked if (r["percent"] - 50) * (main["percent"] - 50) < 0]
    secondary = next(
        (
            r
            for r in ranked[1:]
            if r["key"] != main["key"] and (r["percent"] - 50) * (main["percent"] - 50) >= 0
        ),
        ranked[1],
    )
    third = next((r for r in opposite + ranked if r not in (main, secondary)), None)
    return dict(
        reference_id=model["reference_id"],
        baseline_logit=round(logit, 6),
        observations=[main, secondary, third],
        reference_sources=model["source_count"],
    )


def report(observations):
    """Public, deterministic evidence summary used as a supervised target and a verifier."""
    a, b, c = observations

    def line(e):
        return f"{e['metric']}为{e['value']:g}，同档模型稿占{e['percent']}%"

    opposite = (a["percent"] - 50) * (c["percent"] - 50) < 0
    agreement = (a["percent"] - 50) * (b["percent"] - 50) > 0
    summary = "模型稿" if a["percent"] > 50 else "人工稿"
    if abs(a["percent"] - 50) < 6:
        note = "两类文稿在这些指标上接近。"
    elif agreement:
        note = f"前两项在{summary}中更常见。"
    else:
        note = "这两项给出的信号并不一致。"
    return f"{line(a)}。{line(b)}。{note}{'反向线索' if opposite else '另一个观察'}是{line(c)}。这些比例来自同语种训练样本，不能单独证明来源。"


def clue_table(obs):
    return "\n".join(f"{e['metric']} | {e['value']:g} | {e['percent']}%" for e in obs)
