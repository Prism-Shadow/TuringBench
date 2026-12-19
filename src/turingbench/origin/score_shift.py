"""Fixed-score calibration under changes of generator, with matched questions and complete cells."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from statistics import fmean

from . import alert_study, bands
from .catalog import RESULTS, load_json, save_json
from .challenge_files import MODELS
from .writing import TEXT_DOMAINS

HOME = RESULTS / "score-shift"
DRAWS = 2000
PANELS = ("review", "counts")
HISTORICAL = "human"
ORIGINAL = "ai"
SOURCES = (HISTORICAL, ORIGINAL, *MODELS)
FRESH = (HISTORICAL, *MODELS)
NAMES = {
    "human": "历史稿",
    "ai": "原生成组",
    "glm9": "GLM-4-9B",
    "ministral14": "Ministral-3-14B",
    "qwen9": "Qwen3.5-9B",
}
VERSION = "matched-bands-1"


def review_scores(name, d, external):
    from . import short_inputs, short_study, transfer_review

    archive = short_inputs.inputs(name, transfer_review.CACHE, transfer_review.metadata(name))
    for record, _, _ in transfer_review.archives(name):
        key = record["case"]
        observed = {s: archive.pop((key, s))["native"] for s in record["views"]["native"]}
        if record["split"] == ("external" if external else "test"):
            yield (
                key,
                record["group"],
                {s: short_study.evaluate("review", d, z)[0] for s, z in observed.items()},
            )
    if archive:
        raise ValueError("Extra generated text readings")


def count_scores(d):
    from . import counts as c
    from . import counts_reader as reader
    from .common import read
    from .evidence import calibrated

    _, bundle, _ = reader.resources(d)
    parameters = bundle["parameters"]["chinese"]
    records = {r["case"]: (r["group"], {}) for r in c.matrix(d) if r["split"] == "test"}
    for p in read(c.path(d, "raw")):
        if p["split"] != "test":
            continue
        group, observed = records[p["case"]]
        tag = {"H": HISTORICAL, "M": ORIGINAL}.get(p["tag"], p["tag"])
        if tag in observed:
            raise ValueError("Repeated test result")
        observed[tag] = calibrated(p["output"]["full"]["margin"], parameters)
    for case, (group, observed) in records.items():
        yield case, group, observed


def align(rows, sides):
    if len(set(sides)) != len(sides) or sides[0] != HISTORICAL:
        raise ValueError("Invalid model list")
    seen = set()
    missing = Counter()
    keep = {}
    for case, group, values in rows:
        if (
            case in seen
            or not group
            or not values.keys() <= set(sides)
            or not 0 <= values.get(HISTORICAL, -1) <= 1
        ):
            raise ValueError("Invalid, missing or repeated observation")
        seen.add(case)
        if any(not 0 <= p <= 1 for p in values.values()):
            raise ValueError("Invalid score")
        if values.keys() != set(sides):
            missing.update(set(sides) - values.keys())
        else:
            keep[case] = (group, values)
    missing = dict(sorted(missing.items()))
    if not keep:
        raise ValueError("No common questions")
    return dict(n=len(seen), pairs=len(keep), excluded=len(seen) - len(keep), missing=missing), keep


def interval(x):
    import numpy as np

    return np.quantile(x, [0.025, 0.975]).tolist()


def eligibility(n, groups, hg, mg, eff):
    return bool(n and groups >= 20 and min(hg, mg) >= 5 and eff >= 10)


def summarize(items, m):
    matches = Counter(group for group, _ in items)
    n = len(items)
    eff = n * n / sum(v * v for v in matches.values()) if n else 0
    humans = sum(y == 0 for _, (y, _) in items)
    hg, mg = [len({group for group, (y, p) in items if y == side}) for side in (0, 1)]
    return dict(
        human=humans,
        model=n - humans,
        groups=len(matches),
        effective_groups=eff,
        human_groups=hg,
        model_groups=mg,
        rate=(n - humans) / n if n else None,
        score=fmean(p for group, (y, p) in items) if n else None,
        source=m,
        eligible=eligibility(n, len(matches), hg, mg, eff),
    )


def per_group(picked, keys, observations, i):
    """Within one scenario, joint coverage follows from a union bound over sources and bands."""
    size = len(picked)
    tests = 10 * len(keys)
    total = {}
    for k in keys:
        hits = sum(bands.which(observations[case][1][k]) == i for case in picked)
        total[k] = dict(hits=hits, rate=hits / size, ci=alert_study.bounds(hits, size, tests))
    h = total[HISTORICAL]
    rows = {}
    for k in keys[1:]:
        m = total[k]
        h1, h2 = h["ci"]
        m1, m2 = m["ci"]
        rows[k] = dict(
            share=alert_study.precision(m["rate"], h["rate"], 0.5),
            interval=[alert_study.precision(m1, h2, 0.5), alert_study.precision(m2, h1, 0.5)],
        )
    return dict(n=size, tests=tests, counts=total, sources=rows)


def slice_of_scores(observations, keys, name):
    common = alert_study.pick(name, {key: group for key, (group, _) in observations.items()})
    buckets = {k: [[] for _ in range(10)] for k in keys}
    for group, measure in observations.values():
        for k in keys:
            p = measure[k]
            buckets[k][bands.which(p)].append((group, (int(k != HISTORICAL), p)))
    result = []
    for i, h in enumerate(buckets[HISTORICAL]):
        scores = [summarize(h + buckets[k][i], k) for k in keys[1:]]
        stable = all(t["eligible"] for t in scores)
        rates = [t["rate"] for t in scores]
        scope = [min(rates), max(rates)] if stable else None
        independent = per_group(common, keys, observations, i)
        result.append(
            dict(low=i / 10, high=(i + 1) / 10, by_source=scores, range=scope, one_per_group=independent)
        )
    return result


def calculate(slices, items, sides, shared):
    import numpy as np

    labels, weights = shared
    ids = np.asarray([labels[group] for group, tr in items.values()], int)
    local, idx = np.unique(ids, return_inverse=True)
    n = len(items)
    losses = []
    summaries = {}
    for k in sides[1:]:
        cells = [next(x for x in row["by_source"] if x["source"] == k) for row in slices]
        if sum(x["human"] for x in cells) != n or sum(x["model"] for x in cells) != n:
            raise ValueError("Lost matched observations")
        p = [t[HISTORICAL] for _, t in items.values()] + [t[k] for _, t in items.values()]
        ece = sum(
            (c["human"] + c["model"]) * abs(c["rate"] - c["score"]) for c in cells if c["score"] is not None
        ) / (2 * n)
        losses.append([(t[HISTORICAL] ** 2 + (1 - t[k]) ** 2) / 2 for group, t in items.values()])
        summaries[k] = dict(brier=fmean(losses[-1]), bias=fmean(p) - 0.5, ece=ece)
    # Reduce repeated records to clusters before using common bootstrap weights.
    mat = np.column_stack([np.ones(n), np.array(losses).T])
    compact = np.zeros((len(local), mat.shape[1]))
    np.add.at(compact, idx, mat)
    weighted = weights[:, local] @ compact
    averages = weighted[:, 1:] / weighted[:, :1]
    samples = {}
    for j, k in enumerate(sides[1:]):
        samples[k] = averages[:, j]
        item = summaries[k]
        item["brier_interval"] = interval(samples[k])
        if k != ORIGINAL and ORIGINAL in summaries:
            item["difference"] = item["brier"] - summaries[ORIGINAL]["brier"]
            item["difference_interval"] = interval(samples[k] - samples[ORIGINAL])
    return summaries, samples


def combine(primary, outcomes):
    import numpy as np

    means = {}
    draws = {}
    for k in SOURCES[1:]:
        rows = [outputs["loss"][k] for outputs, samples in outcomes]
        if len(rows) != len(primary):
            raise ValueError("Incomplete domain panel")
        draws[k] = np.mean([samples[k] for _, samples in outcomes], axis=0)
        summary = {label: fmean(q[label] for q in rows) for label in ("brier", "bias", "ece")}
        summary["brier_interval"] = interval(draws[k])
        summary["worse_than_constant"] = sum(t["brier"] > 0.25 for t in rows)
        if k != ORIGINAL:
            summary["difference"] = fmean(q["difference"] for q in rows)
            summary["difference_interval"] = interval(draws[k] - draws[ORIGINAL])
        means[k] = summary
    return means


def build(engine, draws=DRAWS):
    from . import transfer_review
    from .metrics import rand
    from .text_transfer import ARCHIVES

    holds = {}
    g = set()
    if engine not in PANELS:
        raise ValueError("Unknown engine")
    primary = sorted(TEXT_DOMAINS)
    for name, d in sorted(transfer_review.SETTINGS.items()):
        external = name in ARCHIVES
        if external and engine == "counts":
            continue
        keys = FRESH if external else SOURCES
        base = review_scores(name, d, external) if engine == "review" else count_scores(d)
        size, kept = align(base, keys)
        groups = {q[0] for q in kept.values()}
        g.update(groups)
        holds[name] = dict(domain=d, source=name, external=external, **size, groups=len(groups)), kept, keys
    labels = {group: i for i, group in enumerate(sorted(g))}
    weights = rand(VERSION, engine).exponential(size=(draws, len(g)))
    outputs = {}
    pool = []
    for name, (card, items, keys) in holds.items():
        slices = slice_of_scores(items, keys, name)
        values, matrix = calculate(slices, items, keys, (labels, weights))
        outputs[name] = dict(**card, loss=values, bands=slices)
        if not card["external"]:
            pool.append((outputs[name], matrix))
    result = dict(
        version=VERSION,
        engine=engine,
        draws=draws,
        domains=primary,
        macro=combine(primary, pool),
        archives=outputs,
    )
    verify(result)
    save_json(HOME / (engine + ".json"), result)
    print(engine, result["macro"], flush=True)


def verify(result):
    from .text_transfer import ARCHIVES

    engine = result["engine"]
    expected = set("held-" + d for d in TEXT_DOMAINS)
    if engine == "review":
        expected.update(ARCHIVES)
    if (
        engine not in PANELS
        or result["version"] != VERSION
        or set(result["archives"]) != expected
        or result["domains"] != sorted(TEXT_DOMAINS)
    ):
        raise ValueError("Invalid archive panel")
    for name, r in result["archives"].items():
        sides = FRESH if name in ARCHIVES else SOURCES
        if r["pairs"] + r["excluded"] != r["n"] or r["groups"] > r["pairs"] or len(r["bands"]) != 10:
            raise ValueError("Unbalanced source counts")
        if set(r["loss"]) != set(sides[1:]):
            raise ValueError("Invalid loss keys")
        for i, b in enumerate(r["bands"]):
            one = b["one_per_group"]
            if (
                b["low"] != i / 10
                or b["high"] != (i + 1) / 10
                or one["n"] != r["groups"]
                or one["tests"] != len(sides) * 10
                or len({u["human"] for u in b["by_source"]}) != 1
                or [u["source"] for u in b["by_source"]] != list(sides[1:])
            ):
                raise ValueError("Misaligned reference band")
            if (b["range"] is not None) != all(u["eligible"] for u in b["by_source"]):
                raise ValueError("Sparse bands cannot support a range")
            for u in b["by_source"]:
                n = u["human"] + u["model"]
                if u["rate"] != (u["model"] / n if n else None):
                    raise ValueError("Wrong conditional rate")
        for k in sides:
            if sum(row["one_per_group"]["counts"][k]["hits"] for row in r["bands"]) != r["groups"]:
                raise ValueError("Wrong group-sampled total")
        for j in range(len(sides) - 1):
            for role in ("human", "model"):
                if sum(row["by_source"][j][role] for row in r["bands"]) != r["pairs"]:
                    raise ValueError("Inconsistent query counts")


@lru_cache(maxsize=2)
def read_archive(engine):
    raw = load_json(HOME / (engine + ".json"))
    verify(raw)
    return raw["archives"]


def lookup(engine, domain, band):
    """A historical diagnostic only. Restrict it to manually supplied domains."""
    if (
        engine not in PANELS
        or domain not in TEXT_DOMAINS
        or not band
        or band["routing"] != bands.KNOWN
        or not (HOME / (engine + ".json")).is_file()
    ):
        return None
    i = bands.which(band["low"])
    r = read_archive(engine)["held-" + domain]
    v = r["bands"][i]
    if v["high"] != band["high"] or v["low"] != band["low"] or engine != band["reader"]:
        raise ValueError("Incompatible reader or band")
    samples = v["by_source"]
    description = f"固定同一批 {r['pairs']:,} 道题和历史稿，分别用四组模型稿作对照。"
    if v["range"] is not None:
        lo, hi = v["range"]
        description += f"这档实测模型稿比例从 {lo:.1%} 到 {hi:.1%}。"
    else:
        description += "至少一组在这档的样本不足，不列比例范围。"
    description += "每次均按两类各半、原始材料和已知领域计算，不能替代单件来源核查。"
    one = v["one_per_group"]
    external = []
    if engine == "review":
        from .transfer_note import EXTERNAL

        for key, label in EXTERNAL.get(domain, {}).items():
            extra = read_archive(engine)[key]
            if not extra["external"] or extra["domain"] != domain:
                raise ValueError("External reference mismatch")
            rows = extra["bands"][i]["by_source"]
            external.append(
                dict(
                    label=label,
                    pairs=extra["pairs"],
                    groups=extra["groups"],
                    rows=[dict(**row, label=NAMES[row["source"]]) for row in rows],
                )
            )
    return dict(
        external=external,
        pairs=r["pairs"],
        groups=r["groups"],
        description=description,
        range=v["range"],
        excluded=r["excluded"],
        rows=[
            dict(**q, label=NAMES[q["source"]], one_per_group=one["sources"][q["source"]]) for q in samples
        ],
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=PANELS)
    a = parser.parse_args()
    with threadpool_limits(1):
        build(a.engine)
