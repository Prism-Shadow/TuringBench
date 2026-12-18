"""Training-only comparison for descriptive text measurements, holding task and coarse script fixed."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from .catalog import DATA, RESULTS, save_json, schema, sha256
from .common import read
from .writing import TEXT_DOMAINS

MIN_PAIRS = 30
MIN_GROUPS = 10
MIN_UNITS = 5
LABELS = {"han": "汉字为主", "latin": "拉丁字母为主", "mixed": "其他或混排"}
OUT = RESULTS / "text-peers.json"


def script(han, latin):
    # Public feature values are proportions rounded to 7 decimal places.
    if han >= 0.2 and han >= 2 * latin:
        return "han"
    if latin >= 0.2 and latin >= 2 * han:
        return "latin"
    return "mixed"


def limits(n):
    return (4 * n + 4) // 5, (5 * n) // 4


@lru_cache(maxsize=1)
def training(d):
    if d not in TEXT_DOMAINS:
        raise ValueError("Unsupported peer comparison")
    path = DATA / f"{d}.jsonl.gz"
    s = schema(d)
    if sha256(path) != s["sha256"]:
        raise ValueError("Training measurements changed")
    indices = {k: i for i, k in enumerate(s["columns"])}
    features = []
    pairs = []
    for r in read(path):
        if r["split"] != "train":
            continue
        descriptors = [(script(v[indices["han"]], v[indices["latin"]]), v[indices["units"]]) for v in r["x"]]
        features.append(tuple(descriptors))
        pairs.append((r["group"], *r["x"]))
    if len(pairs) != s["counts"]["train"]:
        raise ValueError("Incomplete reference population")
    return indices, features, pairs


@lru_cache(maxsize=512)
def subset(d, variant, n):
    _, descriptors, pairs = training(d)
    a, b = limits(n)
    chosen = []
    nh = nm = 0
    for i, ((human, x), (model, y)) in enumerate(descriptors):
        h = human == variant and a <= x <= b
        m = model == variant and a <= y <= b
        nh += h
        nm += m
        if h and m:
            chosen.append(i)
    counts = Counter(pairs[i][0] for i in chosen)
    return nh, nm, tuple(chosen), counts


def association(human, model, effect):
    change = (model - human) * effect
    return "opposite" if change < 0 else "same" if change > 0 else "equal"


def measure(items, i, low, high, effect, counts):
    h = m = 0
    delta = Counter()
    for g, human, model in items:
        a = low <= human[i] < high
        b = low <= model[i] < high
        h += a
        m += b
        delta[g] += int(b) - int(a)
    n = len(items)
    direction = association(h, m, effect)
    msg = {
        "opposite": "频率差与统计贡献的方向相反。",
        "equal": "两侧同频。",
        "same": "频率差与统计贡献同向。",
    }[direction]
    return dict(
        human=h,
        model=m,
        pairs=n,
        human_rate=h / n,
        model_rate=m / n,
        group_difference=sum(delta[k] / v for k, v in counts.items()) / len(counts),
        direction=direction,
        note=f"只看可比对，模型 {m}/{n}、人类 {h}/{n} 落在这一档。" + msg,
    )


def attach(d, x, evidence):
    cols, _, pairs = training(d)
    variant = script(x[cols["han"]], x[cols["latin"]])
    n = int(x[cols["units"]])
    nh, nm, indices, counts = subset(d, variant, n)
    k, g = len(indices), len(counts)
    a, b = limits(n)
    supported = n >= MIN_UNITS and k >= MIN_PAIRS and g >= MIN_GROUPS
    short = (
        f"同域训练中，{LABELS[variant]}且有 {a} 至 {b} 个字词单元的材料，"
        f"人类 {nh:,} 份、模型 {nm:,} 份。两侧都符合的有 {k:,} 对，来自 {g:,} 组。"
    )
    caution = None
    if supported:
        items = [pairs[i] for i in indices]
        for side in evidence.values():
            for entry in side:
                lo, hi = entry["training_bin"]
                low = -float("inf") if lo is None else lo
                high = float("inf") if hi is None else hi
                entry["peers"] = measure(items, cols[entry["key"]], low, high, entry["effect"], counts)
    else:
        caution = (
            f"相近文字和篇幅的同题参照有限（{k:,} 对、{g:,} 组）。"
            "下方全域统计可能混入其他篇幅或文字类型，请勿据此认定来源。"
        )
    return dict(
        script=variant,
        units=n,
        range=[a, b],
        human=nh,
        model=nm,
        pairs=k,
        groups=g,
        available=supported,
        summary=short,
        warning=caution,
    )


def audit():
    from .classify import artifacts
    from .evidence import explain, table, target

    counts = Counter()
    by = []
    for d in sorted(TEXT_DOMAINS):
        s, ref, _, _ = artifacts(d)
        rows = {"human": Counter(), "model": Counter()}
        for r in read(DATA / f"{d}.jsonl.gz"):
            if r["split"] != "test":
                continue
            for label, x in zip(rows, r["x"], strict=True):
                stats = rows[label]
                stats["observations"] += 1
                signals = explain(ref, x, target(table(ref, x)), s)
                report = attach(d, x, signals)
                entries = [v for side in signals.values() for v in side]
                stats["measurements"] += len(entries)
                if not report["available"]:
                    stats["no_matches"] += int(report["pairs"] == 0)
                    continue
                stats["eligible"] += 1
                stats["reported"] += len(entries)
                inversions = 0
                for t in entries:
                    baseline = association(*t["training_counts"], t["effect"])
                    p = t["peers"]
                    stats["all_" + baseline] += 1
                    stats["peer_" + p["direction"]] += 1
                    stats["previously_same_now_opposite"] += int(
                        baseline == "same" and p["direction"] == "opposite"
                    )
                    inversions += int(p["direction"] == "opposite")
                stats["has_opposite"] += int(inversions > 0)
        for key, stats in rows.items():
            if stats["observations"] != s["counts"]["test"] or stats["reported"] != sum(
                stats["peer_" + k] for k in ("same", "equal", "opposite")
            ):
                raise ValueError("Inconsistent text evaluations")
            by.append(dict(domain=d, source=key, **stats))
            counts.update(stats)
    save_json(
        OUT,
        dict(
            minimum_pairs=MIN_PAIRS,
            minimum_groups=MIN_GROUPS,
            minimum_units=MIN_UNITS,
            total=dict(counts),
            conditions=by,
        ),
    )
    print(counts)


if __name__ == "__main__":
    audit()
