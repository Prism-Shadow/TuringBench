"""Bounds on alert precision with a fixed mix or a prompt-dependent choice of generator."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from . import alert_study as reference
from .catalog import RESULTS, load_json, save_json, sha256
from .common import uid

OUT = RESULTS / "text-transfer" / "selection.json"
SETTINGS = reference.PRIORS
THRESHOLDS = (50, 80, 90)
LABELS = reference.LABELS
REFERENCE = "human"


def region(human, lower, upper, prior, label):
    """Optimize over the conditional model hit rate, with the human rate held fixed."""
    if not (0 <= human <= 1 and 0 <= lower <= upper <= 1 and 0 < prior < 1 and label in LABELS):
        raise ValueError("Check selection limits")
    h = human * (1 - prior)
    rates = []
    for f in (lower, upper):
        m = f * prior
        if h + m:
            rates.append((m if label == "model" else h) / (h + m))
    return dict(
        share=[min(rates), max(rates)] if rates else None,
        no_alert_possible=(h + lower * prior == 0),
        frequency=[h + lower * prior, h + upper * prior],
    )


def bound(human, lower, upper, p, label):
    """Project the one joint interval rectangle. This also covers data-dependent endpoints."""
    H0, H1 = human
    if not 0 <= H0 <= H1 <= 1:
        raise ValueError("Check the historical interval")
    values = [region(h, lower, upper, p, label) for h in (H0, H1)]
    possible = [x for r in values if r["share"] for x in r["share"]]
    return [min(possible), max(possible)] if possible else None


def envelope(counts, n, generators, prevalence, label):
    p = prevalence / 100
    h = counts[REFERENCE]
    out = {}
    for key, lows, highs in (
        ("fixed", generators, generators),
        ("varying", ("all",), ("any",)),
    ):
        a = min(counts[m]["n"] for m in lows) / n
        b = max(counts[m]["n"] for m in highs) / n
        result = region(h["n"] / n, a, b, p, label)
        if "ci" in h:
            lo = min(counts[m]["ci"][0] for m in lows)
            hi = max(counts[m]["ci"][1] for m in highs)
            result["joint"] = bound(h["ci"], lo, hi, p, label)
            if result["share"] and not (
                result["joint"][0] <= result["share"][0] <= result["share"][1] <= result["joint"][1]
            ):
                raise ValueError("Interval does not cover observed range")
        out[key] = result
    x, y = out["fixed"], out["varying"]
    if x["share"] and not (y["share"][0] <= x["share"][0] and y["share"][1] >= x["share"][1]):
        raise ValueError("Fixed range is not feasible for varying generators")
    return out


def indicators(keys, scores, generators, setting, label):
    sources = (REFERENCE, *generators)
    if (
        not generators
        or len(set(sources)) != len(sources)
        or set(sources) & {"any", "all"}
        or not keys
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Expected unique prompts and generators")
    counts = Counter()
    for case in keys:
        record = scores[case]
        if set(record) != set(sources) or any(
            r[setting] not in (*LABELS, "uncertain") for r in record.values()
        ):
            raise ValueError("Missing or unexpected comparison")
        hits = [k for k in generators if record[k][setting] == label]
        counts.update(hits)
        counts["all"] += len(hits) == len(generators)
        counts["any"] += bool(hits)
        counts[REFERENCE] += record[REFERENCE][setting] == label
    return {k: counts[k] for k in (*sources, "all", "any")}


def measure(keys, scores, generators, original, family):
    n = len(keys)
    if n != original["n"]:
        raise ValueError("Mismatched group selection")
    events = {}
    curves = []
    for setting in SETTINGS:
        table = {}
        for label in LABELS:
            totals = indicators(keys, scores, generators, setting, label)
            row = {}
            for source, hits in totals.items():
                if source not in ("all", "any"):
                    expected = original["triggers"][source][str(setting)][label]
                    if hits != expected["n"]:
                        raise ValueError("Different trigger count")
                row[source] = dict(n=hits)
                if family:
                    row[source]["ci"] = reference.bounds(hits, n, family)
            table[label] = row
        events[str(setting)] = table
        for percent in SETTINGS if setting == 50 else (setting,):
            curves.append(
                dict(
                    setting=setting,
                    prevalence=percent,
                    **{side: envelope(table[side], n, generators, percent, side) for side in LABELS},
                )
            )
    return dict(n=n, selection=uid("selection", sorted(keys)), events=events, scenarios=curves)


def study(name, old, family):
    meta, cases, scores = reference.stream(name)
    sides = list(meta.pop("sides"))
    if sides != old["sides"] or not all(meta[k] == old[k] for k in meta) or sides[0] != REFERENCE:
        raise ValueError("Mismatched comparison groups")
    answers = {}
    for how, selected, correction in (
        ("one", reference.pick(name, cases), family),
        ("full", sorted(cases), None),
    ):
        previous = old["one" if how == "one" else "all"]
        answers[how] = measure(selected, scores, sides[1:], previous, correction)
    return dict(**meta, generators=sides[1:], **answers)


def summary(panels):
    primary = [v["one"] for v in panels.values() if v["split"] == "test"]
    if len(primary) != 12:
        raise ValueError("Expected the twelve specified-domain reading tasks")
    rows = []
    for cohort in zip(*(p["scenarios"] for p in primary), strict=True):
        settings = {(r["setting"], r["prevalence"]) for r in cohort}
        if len(settings) != 1:
            raise ValueError("Inconsistent combinations")
        setting, prevalence = settings.pop()
        result = dict(setting=setting, prevalence=prevalence)
        for direction in LABELS:
            figures = {}
            for mode in ("fixed", "varying"):
                results = [r[direction][mode] for r in cohort]
                available = [v for v in results if v["share"] is not None and not v["no_alert_possible"]]
                figures[mode] = dict(
                    eligible=len(available),
                    joint_lower={
                        str(t): sum(v["joint"][0] >= t / 100 for v in available) for t in THRESHOLDS
                    },
                    empirical_lower={
                        str(t): sum(v["share"][0] >= t / 100 for v in available) for t in THRESHOLDS
                    },
                )
            result[direction] = figures
        rows.append(result)
    return rows


@lru_cache(maxsize=1)
def data():
    result = load_json(OUT)
    if result["reference"] != sha256(reference.OUTPUT) or result["family"] != 1080:
        raise ValueError("Stale reading probabilities")
    return result["panels"]


def context(d, direction, prior):
    """Only historical coverage. No re-scoring, auto-routing, fallback or extrapolation."""
    if direction not in LABELS or prior not in {pct / 100 for pct in SETTINGS}:
        return None
    key = "held-" + d
    if key not in data():
        return None
    panel = data()[key]
    sample = panel["one"]
    if panel["domain"] != d or panel["split"] != "test":
        raise ValueError("Misaligned selection panel")
    p = round(100 * prior)
    (curve,) = [v[direction] for v in sample["scenarios"] if v["setting"] == v["prevalence"] == p]
    events = sample["events"][str(p)][direction]
    label = {"human": "偏人类", "model": "偏模型"}[direction]
    n = sample["n"]
    h, low, high = (events[k]["n"] for k in (REFERENCE, "all", "any"))
    note = (
        f"假定来源占比符合所设先验。在同领域 {n:,} 个历史组中各取一题，"
        f"{h} 份历史稿得到{label}提示。四份生成稿全得到该提示的有 {low} 题，"
        f"至少一份得到该提示的有 {high} 题。"
    )

    def interval(b):
        values = ["低于 0.1%" if 0 < u < 0.001 else "高于 99.9%" if 0.999 < u < 1 else f"{u:.1%}" for u in b]
        return values[0] if values[0] == values[1] else " 至 ".join(values)

    titles = {"fixed": "选用生成器与题目无关", "varying": "允许逐题选稿"}
    rows = []
    for mode, title in titles.items():
        result = curve[mode]
        if result["share"] is None:
            sentence = "抽中的材料没有该方向提示，无法估计正确占比。"
        else:
            sentence = (
                f"该方向提示中正确占比的样本范围为 {interval(result['share'])}，"
                f"计入抽样误差后的保守范围为 {interval(result['joint'])}。"
            )
            if result["no_alert_possible"]:
                sentence += "有些选择下没有这类提示，只能对有提示的情况计算比例。"
        rows.append(dict(title=title, text=sentence, **result))
    return dict(
        direction=direction,
        groups=n,
        prior=prior,
        human=h,
        all=low,
        any=high,
        description=note,
        rows=rows,
        caution="只比较这四份已知生成稿。范围描述成批提示的正确占比，无法说明这份材料的来源。"
        "未见过的模型、题库和选稿方式可能超出范围。",
    )


def lines(limits):
    return [
        "",
        "换生成器后同向提示的可信度",
        limits["description"],
        *(v["title"] + "时，" + v["text"] for v in limits["rows"]),
        limits["caution"],
    ]


def main():
    original = load_json(reference.OUTPUT)
    # Includes the historical rate, each generator, all, and any, for each side and setting.
    family = len(SETTINGS) * len(LABELS) * sum(len(r["sides"]) + 2 for r in original.values())
    if len(original) != 16 or family != 1080:
        raise ValueError("Unexpected set of comparisons")
    panels = {name: study(name, old, family) for name, old in original.items()}
    save_json(
        OUT, dict(reference=sha256(reference.OUTPUT), family=family, panels=panels, summary=summary(panels))
    )


if __name__ == "__main__":
    main()
