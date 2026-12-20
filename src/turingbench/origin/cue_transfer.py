"""Cross-group, post-decision replication checks for matched measurement bins. No model or numeric imports."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

from . import archive_set, genres
from . import counts as c
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256
from .common import dump, read

OUT = RESULTS / "cue-transfer"
SUMMARY = OUT / "summary.json"
PROMPTS = ("glm9", "ministral14", "qwen9")
VISUAL = ("poster", "slide-aesthetics", "storyboard", "finished-video")
GRAPHICS = ("web-ui", "data-viz")
CHANGES = {"photo-32": "jpeg", "speech": "narrow", "game-cooperation": "no_op"}
ALTERNATE = {
    "browser-exploration": ("distance-informed-logit",),
    "desktop-workflow": ("recency-global",),
    "error-recovery": ("repair-state-1",),
    "game-exploration": ("grid-independent-v2",),
    "interaction-pace": ("log-ar-gaussian",),
    "photo": ("flux_schnell", "pixart_sigma"),
    "proactive-speaking": ("turn-logit",),
    "restraint": ("turn-logit",),
}
LABEL = {
    "original": "原组",
    "glm9": "GLM-4-9B",
    "ministral14": "Ministral-3-14B",
    "qwen9": "Qwen3.5-9B",
    "qvl": "Qwen3-VL",
    "ministral": "Ministral-3-3B",
    "chatgpt": "ChatGPT",
    "cohere": "Cohere",
    "cohere-chat": "Cohere Chat",
    "gpt3": "GPT-3",
    "gpt4": "GPT-4",
    "distance-informed-logit": "含目标距离的点击策略",
    "recency-global": "全局切换策略",
    "repair-state-1": "短历史纠错策略",
    "grid-independent-v2": "独立网格策略",
    "log-ar-gaussian": "高斯残差节奏",
    "turn-logit": "接话统计模型",
    "flux_schnell": "FLUX.1 schnell",
    "pixart_sigma": "PixArt-Σ",
    "jpeg": "两侧重存 JPEG",
    "no_op": "无效移动计为等待",
    "narrow": "两侧语音限带",
}
STATUS = {"same": "同向", "opposite": "反向", "mixed": "不一致", "sparse": "样本少"}
SIDES = ("model", "human")
ALL = c.FOLDS
VERSION = "cross-group-bins-v1"


def names(d):
    if d in archive_set.DOMAINS or d in GRAPHICS or d == "python":
        keys = PROMPTS
    elif d in genres.LABELS:
        keys = genres.EXTRA
    elif d in VISUAL:
        keys = ("qvl", "ministral")
    elif d in CHANGES:
        keys = (CHANGES[d],)
    else:
        keys = ALTERNATE[d]
    return ("original", *keys)


def path(d):
    if d not in c.NAMES:
        raise ValueError("Unknown domain")
    return OUT / (d + ".json")


def alternate(d, original):
    """Map case -> pairs. Only matched cases are permitted. The first pair is always the primary contrast."""
    pool = {r["case"]: r for r in original}
    if len(pool) != len(original):
        raise ValueError("Duplicate primary case")

    def add(k, versions):
        human, ai = pool[k]["x"]
        return [[human, ai], *[[human, x] for x in versions]]

    if d in genres.LABELS:
        slots = [genres.CONFIGS.index((m, "sampling", "no")) for m in genres.EXTRA]
        for r in genres.checked(d):
            k = r["case"]
            if k not in pool:
                continue
            h = pool[k]
            if (
                r["split"] != "test"
                or h["group"] != r["group"]
                or h["x"] != [r["human"], r["ai"][r["primary"]]]
            ):
                raise ValueError("Changed historical genre")
            if all(r["ai"][j] is not None for j in slots):
                yield k, add(k, (r["ai"][j] for j in slots))
    elif d in archive_set.DOMAINS or d == "python":
        src = DATA / "challenge" / (d + ".jsonl.gz")
        info = load_json(DATA / "challenge/index.json")[d]
        if sha256(src) != info["sha256"] or schema(d)["sha256"] != info["measurement_sha256"]:
            raise ValueError("Changed alternate material")
        for r in read(src):
            k = r["case"]
            if k not in pool:
                continue
            if r["split"] != "test" or r["group"] != pool[k]["group"]:
                raise ValueError("Changed alternate group")
            if all(m in r["x"] and r["x"][m] is not None for m in PROMPTS):
                yield k, add(k, (r["x"][m] for m in PROMPTS))
    elif d in VISUAL:
        home = DATA / "visual-transfer"
        src = home / (d + ".jsonl.gz")
        meta = load_json(home / "index.json")[d]
        if sha256(src) != meta["sha256"] or schema(d)["sha256"] != meta["base"]:
            raise ValueError("Wrong visual archive")
        for r in read(src):
            k = r["case"]
            if k in pool:
                yield k, add(k, (r["measurements"][m][0]["x"] for m in names(d)[1:]))
    elif d in GRAPHICS:
        for r in read(DATA / "graphics.jsonl.gz"):
            k = r["case"]
            if k not in pool:
                continue
            q = r["systems"]
            if r["domain"] != d or r["split"] != "test" or r["group"] != pool[k]["group"]:
                raise ValueError("Wrong graphics source")
            if [q[t]["full"] for t in ("human", "q4")] != pool[k]["x"]:
                continue
            if all(q[m]["status"] == "ok" and q[m]["full"] for m in PROMPTS):
                yield k, add(k, (q[m]["full"] for m in PROMPTS))
    else:
        for r in matrix(d, ["test"]):
            k = r["case"]
            if k not in pool:
                continue
            if r["x"] != pool[k]["x"] or r["group"] != pool[k]["group"]:
                raise ValueError("Wrong comparison pair")
            if d in CHANGES:
                yield k, [r["x"], r["stress"][CHANGES[d]]]
            else:
                yield k, add(k, (r["other"][m] for m in ALTERNATE[d]))


def classify(score, sign):
    m, h, mg, hg, tied = score
    if m + h < c.QUALIFY or mg + hg + tied < c.MIN_GROUPS:
        return "sparse"
    a, b = (m - h) * sign, (mg - hg) * sign
    if a > 0 and b > 0:
        return "same"
    if a < 0 and b < 0:
        return "opposite"
    return "mixed"


def label(statuses):
    if all(x == "same" for x in statuses):
        return "same"
    if "opposite" in statuses:
        return "opposite"
    if "sparse" in statuses:
        return "sparse"
    return "mixed"


def bins(terms):
    return {
        (r["column"], j): 1 if m > h else -1
        for r in terms
        for j, (m, h, groups) in enumerate(r["cells"])
        if m + h >= c.QUALIFY and m != h and groups >= c.MIN_GROUPS
    }


def collect(original, variants, terms, settings):
    """Store sufficient statistics per fold, counting a group once even when several items change sides."""
    scores = bins(terms)

    def arrays():
        return {idx: [[0] * 5 for _ in settings] for idx in scores}

    folds = [arrays() for _ in range(ALL)]
    sizes = [[0, 0] for _ in range(ALL)]
    grouped = defaultdict(list)
    for r in original:
        if r["case"] in variants:
            grouped[r["group"]].append(r["case"])
    for group, cases in grouped.items():
        block = c.fold(group)
        sizes[block][0] += len(cases)
        sizes[block][1] += 1
        pending = defaultdict(lambda: [0, 0])
        for k in cases:
            pairs = variants[k]
            if len(pairs) != len(settings):
                raise ValueError("Different cells use different versions")
            for j, (h, m) in enumerate(pairs):
                for t in terms:
                    ix = t["column"]
                    a = bisect_right(t["cuts"], h[ix])
                    b = bisect_right(t["cuts"], m[ix])
                    if a == b:
                        continue
                    if (ix, a) in scores:
                        pending[ix, a, j][1] += 1
                    if (ix, b) in scores:
                        pending[ix, b, j][0] += 1
        for (ix, l, j), (m, h) in pending.items():
            values = folds[block][ix, l][j]
            values[0] += m
            values[1] += h
            values[2 if m > h else 3 if m < h else 4] += 1
    counts = [
        [sum(v[j] for i, v in enumerate(sizes) if i != omit) for j in (0, 1)] for omit in range(ALL + 1)
    ]
    out = {}
    for (ix, k), sign in scores.items():
        series = []
        for omit in range(ALL + 1):
            combined = [
                [sum(folds[i][ix, k][j][column] for i in range(ALL) if i != omit) for column in range(5)]
                for j in range(len(settings))
            ]
            if any(v[0] + v[1] > counts[omit][0] or sum(v[2:]) > counts[omit][1] for v in combined):
                raise ValueError("Mismatched counts")
            tags = [classify(v, sign) for v in combined]
            series.append([label(tags), tags, combined])
        out[f"{ix}.{k}"] = series
    return counts, out


def signature(ref, cells, terms=None):
    if terms is None:
        terms = {t["column"]: t for t in ref["terms"]}
    keys = {}
    for side, pos in c.leaders(cells).items():
        j, v, m, h, rank = cells[pos]
        t = terms[j]
        b = bisect_right(t["cuts"], v)
        if [m, h] != t["cells"][b][:2] or c.rank(m, h) != rank:
            raise ValueError("Wrong reference cell")
        keys[side] = f"{j}.{b}"
    return keys


def tally(records, regions, ref):
    counts = defaultdict(Counter)
    used = defaultdict(set)
    terms = {v["column"]: v for v in ref["terms"]}
    for r in records:
        for x in r["x"]:
            slot = c.fold(r["group"])
            for side, k in signature(ref, c.clues(ref, x), terms).items():
                value, labels, _ = regions[k][slot]
                for block in (side, "all"):
                    a = counts[block]
                    a[value] += 1
                    a["n"] += 1
                    a["original_same"] += labels[0] == "same"
                    a["later_opposite"] += labels[0] == "same" and "opposite" in labels[1:]
                    used[block].add(k)
    return {
        key: dict(
            n=counts[key]["n"],
            cells=len(used[key]),
            **{q: counts[key][q] for q in (*STATUS, "original_same", "later_opposite")},
        )
        for key in (*SIDES, "all")
    }


def build(d):
    ref = c.reference(d)
    records = [r for r in c.matrix(d) if r["split"] == "test"]
    versions = {}
    for k, pairs in alternate(d, records):
        if k in versions or any(len(x) != len(ref["columns"]) for pair in pairs for x in pair):
            raise ValueError("Duplicate or malformed comparison")
        versions[k] = pairs
    by = names(d)
    lengths, regions = collect(records, versions, ref["terms"], by)
    if lengths[ALL][0] != len(versions) or len(versions) == 0:
        raise ValueError("Wrong comparable population")
    info = dict(
        version=VERSION,
        domain=d,
        comparison="processing" if d in CHANGES else "systems",
        test=len(records),
        paired=len(versions),
        groups=lengths[ALL][1],
        settings=by,
        labels=[LABEL[k] for k in by],
        reference=sha256(c.path(d, "reference")),
        shown=tally(records, regions, ref),
    )
    path(d).parent.mkdir(exist_ok=True, parents=True)
    path(d).write_text(
        dump(dict(**info, denominators=lengths, bins=regions)) + "\n", encoding="utf8", newline="\n"
    )
    return info


@lru_cache(maxsize=36)
def book(d):
    doc = load_json(path(d))
    if (
        doc["version"] != VERSION
        or doc["domain"] != d
        or tuple(doc["settings"]) != names(d)
        or doc["reference"] != sha256(c.path(d, "reference"))
        or doc["labels"] != [LABEL[k] for k in names(d)]
        or doc["denominators"][ALL] != [doc["paired"], doc["groups"]]
    ):
        raise ValueError("Different cross-group experiment")
    return doc


@lru_cache(maxsize=36)
def excluded_folds(d):
    return {r["case"]: c.fold(r["group"]) for r in c.matrix(d) if r["split"] == "test"}


def explanation(status):
    return {
        "same": "全部同向",
        "opposite": "出现反向",
        "sparse": "有设置样本少",
        "mixed": "对数和组数未形成一致方向",
    }[status]


def describe(item):
    rates = item["ratings"]
    label = "改变处理" if item["comparison"] == "processing" else "更换模型或策略"
    qualifier = "已排除同组。" if item["excluded"] else ""
    return (
        f"{label}后核对 {item['pairs']:,} 道共同题，{item['groups']:,} 组。{qualifier}"
        f"原组在内 {len(rates)} 个设置，{sum(z['status'] == 'same' for z in rates)} 个同向，"
        f"{sum(z['status'] == 'opposite' for z in rates)} 个反向，{sum(z['status'] == 'sparse' for z in rates)} 个样本少，"
        f"{sum(z['status'] == 'mixed' for z in rates)} 个方向不一致。"
    )


def detail(doc, code, omit):
    if omit not in range(ALL + 1):
        raise ValueError("Invalid held-out fold")
    n, g = doc["denominators"][omit]
    summary_status, tags, values = doc["bins"][code][omit]
    ratings = []
    for tag, row, name in zip(tags, values, doc["labels"], strict=True):
        m, h, mg, hg, same = row
        ratings.append(
            dict(
                label=name,
                model=m,
                human=h,
                model_groups=mg,
                human_groups=hg,
                tied_groups=same,
                status=tag,
                direction=STATUS[tag],
            )
        )
    item = dict(
        cell=code,
        pairs=n,
        groups=g,
        comparison=doc["comparison"],
        status=summary_status,
        label=explanation(summary_status),
        excluded=omit < ALL,
        ratings=ratings,
    )
    item["description"] = describe(item)
    return item


def evidence(d, ref, cells, case=None):
    doc = book(d)
    omit = excluded_folds(d)[case] if case is not None else ALL
    return {side: detail(doc, k, omit) for side, k in signature(ref, cells).items()}


def aggregate(items):
    rows = [v["shown"]["all"] for v in items]
    return dict(
        domains=len(items),
        test=sum(v["test"] for v in items),
        paired=sum(v["paired"] for v in items),
        total={k: sum(r[k] for r in rows) for k in rows[0]},
        equal_domain={
            k: fmean(r[k] / r["n"] for r in rows if r["n"])
            for k in (*STATUS, "original_same", "later_opposite")
        },
    )


def summary():
    results = {}
    for d in c.NAMES:
        v = build(d)
        results[d] = v
        print(d, v["test"], v["paired"], v["shown"]["all"], flush=True)
    by = {
        group: aggregate([r for r in results.values() if r["comparison"] == group])
        for group in ("systems", "processing")
    }
    print(by)
    save_json(SUMMARY, dict(version=VERSION, folds=ALL, domains=results, totals=by))


if __name__ == "__main__":
    summary()
