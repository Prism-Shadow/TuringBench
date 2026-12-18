"""Check repeated alerts using calibration ranks of complete source groups.

GROUP_ALERT_PLAN.md freezes the comparison. Conditioning on the published
calibration scores or treating different windows as independent is not justified.
Only the model-alert direction is studied. None of these rules changes inference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import isclose, isfinite
from statistics import mean, median

from .catalog import CORE, DOMAINS, RESULTS, load_json, matrix, save_json
from .common import uid
from .decision import decide, test_flags
from .evidence import VERSION, calibrated
from .writing import TEXT_DOMAINS

RATES = (5, 1)
SUMMARY = RESULTS / "group-alerts.json"
FIELDS = ("fpr", "group_fpr", "tpr", "group_tpr")
ENGINES = ("lora", "direct", "review")


@dataclass(frozen=True)
class Pair:
    case: str
    group: str
    margins: tuple[float, float]
    issued: tuple[bool, bool]

    def __post_init__(self):
        if not self.case or not self.group or len(self.margins) != 2 or len(self.issued) != 2:
            raise ValueError("Expected one matched pair")
        if not all(isfinite(s) for s in self.margins) or not all(isinstance(v, bool) for v in self.issued):
            raise ValueError("Invalid score or model flag")


def threshold(values, percent):
    """Inclusive ties in the upper-tail p-value, strict comparison to this threshold."""
    if not isinstance(percent, int) or not 0 < percent < 100:
        raise ValueError("Use an integer percentage between 1 and 99")
    ordered = sorted(values, reverse=True)
    n = len(ordered)
    if not n or not all(isfinite(x) for x in ordered):
        raise ValueError("Missing calibration values")
    k = (n + 1) * percent // 100
    return dict(n=n, k=k, bound=k / (n + 1), threshold=ordered[k - 1] if k else None)


def cutoffs(cal, percent):
    maxima = defaultdict(lambda: -float("inf"))
    values = []
    for g, s in cal:
        if not g or not isfinite(s):
            raise ValueError("Malformed calibration entry")
        values.append(s)
        maxima[g] = max(maxima[g], s)
    return dict(windows=threshold(values, percent), maxima=threshold(maxima.values(), percent))


def excess(n, m, k, x):
    """Upper tail for x strictly exceeding groups using exchangeability of ranks."""
    if not (n > 0 and m > 0 and 0 <= k <= n and 0 <= x <= m):
        raise ValueError("Invalid calibration rank or observed count")
    if not k or not x:
        return 1.0
    from scipy.stats import hypergeom

    return float(hypergeom.cdf(k - 1, n + m, n, k + x - 1))


def adjusted(pvalues):
    running = 0.0
    out = {}
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda r: r[1])):
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        running = max(running, p * (len(pvalues) - i))
        out[key] = min(running, 1.0)
    return out


def totals(pairs, groups, thresholds=None, require_original=True):
    value = thresholds["threshold"] if thresholds is not None else -float("inf")
    if value is None:
        value = float("inf")
    counts = []
    seen = []
    for y in (0, 1):
        hits = [r.group for r in pairs if (not require_original or r.issued[y]) and r.margins[y] > value]
        counts.append(len(hits))
        seen.append(len(set(hits)))
    h, m = counts
    g, t = seen
    return dict(
        human=h,
        model=m,
        human_groups=g,
        model_groups=t,
        fpr=h / len(pairs),
        tpr=m / len(pairs),
        group_fpr=g / groups,
        group_tpr=t / groups,
    )


def sizes(groups):
    counts = list(Counter(groups).values())
    return dict(
        groups=len(counts),
        n=sum(counts),
        median=median(counts),
        max=max(counts),
        repeated=sum(s > 1 for s in counts),
    )


def evaluate(pairs, limits, original, diagnose=False):
    """The fixed gates can only remove alerts. Report their intersection separately."""
    if not pairs or len({r.case for r in pairs}) != len(pairs):
        raise ValueError("Missing or duplicate material")
    stat = sizes(r.group for r in pairs)
    g = stat["groups"]
    existing = totals(pairs, g)
    if (original["groups"], original["real"]) != (g, len(pairs)) or any(
        not isclose(original["issued_" + k], existing[k], abs_tol=1e-10) for k in ("tpr", "fpr")
    ):
        raise ValueError(("Did not reproduce prior model alerts", stat, existing))
    report = dict(**stat, original=existing, levels={})
    for pct, settings in limits.items():
        opt = settings["maxima"]
        plain = totals(pairs, g, opt, False)
        both = totals(pairs, g, opt)
        simple = totals(pairs, g, settings["windows"])
        for k in FIELDS:
            if both[k] > min(existing[k], plain[k]) or simple[k] > existing[k]:
                raise ValueError("Filtering generated new alerts")
        report["levels"][str(pct)] = dict(windows=simple, maxima=both, raw_maxima=plain)
        if diagnose and pct == 5:
            report["tail"] = excess(opt["n"], g, opt["k"], plain["human_groups"])
    return report


def primary(d):
    from . import predictions, short_inputs, short_study
    from .classify import artifacts

    spec, references, cfg, metrics = artifacts(d)
    scopes = ENGINES if d in TEXT_DOMAINS else ("lora",)
    if d in TEXT_DOMAINS:
        texts = short_inputs.inputs(d)
        rows = load_json(RESULTS / "short-text" / f"{d}.json")["scores"]
        metrics.update({r["engine"]: r for r in rows if r["split"] == "test" and r["view"] == "native"})
    cache = predictions.replay(d)
    pairs = defaultdict(list)
    cal = defaultdict(list)
    known = defaultdict(set)
    seen = set()
    for row in matrix(d, ("cal", "test")):
        split, c, g = (row[k] for k in ("split", "case", "group"))
        if c in seen:
            raise ValueError("Duplicate case")
        seen.add(c)
        known[split].add(g)
        for e in scopes:
            alerts = []
            scores = []
            for i, x in enumerate(row["x"]):
                if split == "cal" and i == 1:
                    break
                if e == "lora":
                    z = cache[uid(VERSION, d, x)]["margin"]
                    if split == "test":
                        p = calibrated(z, cfg[e])
                        flags = test_flags(row, i, spec, references, cfg["languages"])
                        verdict = decide(cfg[e], p, p, flags)[0]
                else:
                    excerpt = texts[c, i]["native"]
                    z = excerpt["margin"]
                    if split == "test":
                        verdict = short_study.evaluate(e, d, excerpt)[2]
                if split == "cal":
                    cal[e].append((g, z))
                else:
                    scores.append(z)
                    alerts.append(verdict == "model")
            if split == "test":
                pairs[e].append(Pair(c, g, tuple(scores), tuple(alerts)))
    if known["cal"] & known["test"]:
        raise ValueError("Test and calibration groups overlap")
    for e in scopes:
        if (len(cal[e]), len(known["cal"])) != (spec["counts"]["cal"], spec["groups"]["cal"]):
            raise ValueError("Incomplete calibration")
        limits = {p: cutoffs(cal[e], p) for p in RATES}
        report = evaluate(pairs[e], limits, metrics[e], e != "review")
        yield e, dict(calibration=sizes(g for g, _ in cal[e]), limits=limits, test=report)


def external(name, primary_results):
    from . import short_inputs, short_study, transfer, transfer_review
    from .classify import artifacts

    d = transfer_review.SETTINGS[name]
    key = "new-" + name
    inputs = list(transfer_review.lora_items(key))
    margins = transfer.predictions(key, "lora", d, inputs)
    stored = {r["key"]: z for r, z in zip(inputs, margins, strict=True)}
    texts = short_inputs.inputs(name, transfer_review.CACHE, transfer_review.metadata(name))
    cfg = artifacts(d)[2]["lora"]
    metrics = load_json(RESULTS / "text-transfer" / "assessment" / f"{name}.json")["external"]
    control = {
        (r["engine"], r["model"]): r
        for r in metrics
        if r["view"] == "native" and r["model"] != "human" and r["engine"] in ENGINES
    }
    pairs = defaultdict(list)
    for r, _, _ in transfer_review.archives(name):
        c = r["case"]
        values = {}
        for source in r["views"]["native"]:
            q = texts[c, source]["native"]
            z = stored[c, "native", source]
            p = calibrated(z, cfg)
            values["lora", source] = (z, decide(cfg, p, p, q["flags"])[0] == "model")
            for e in ("direct", "review"):
                values[e, source] = (q["margin"], short_study.evaluate(e, d, q)[2] == "model")
        for e, model in control:
            h, m = values[e, "human"], values[e, model]
            pairs[e, model].append(Pair(c, r["group"], (h[0], m[0]), (h[1], m[1])))
    if len(pairs) != 9:
        raise ValueError("Incomplete archive")
    results = defaultdict(dict)
    for (e, model), rows in sorted(pairs.items()):
        results[e][model] = evaluate(rows, primary_results[d][e]["limits"], control[e, model])
    return dict(domain=d, scores=results)


def summarize(items):
    """No implicit weighting by number of human or machine observations."""
    if not items:
        return None
    return dict(
        domains=len(items),
        **{k: mean(row[k] for row in items) for k in FIELDS},
        counts={k: sum(row[k] for row in items) for k in ("human", "model", "human_groups", "model_groups")},
    )


def macro(reports, domains, e):
    series = [reports[d][e] for d in sorted(domains)]
    out = {}
    for percent in RATES:
        for part, rows in (
            ("all", series),
            ("supported", [a for a in series if a["limits"][percent]["maxima"]["k"]]),
        ):
            tests = [r["test"] for r in rows]
            level = str(percent)
            results = {"original": summarize([t["original"] for t in tests])}
            for field in ("maxima", "windows", "raw_maxima"):
                results[field] = summarize([t["levels"][level][field] for t in tests])
            out.setdefault(level, {})[part] = results
    return out


@lru_cache(maxsize=1)
def public_report():
    return load_json(SUMMARY)["domains"]


def context(domain, engine):
    """Describe opportunities for false alerts, without evaluating the user's own scores here."""
    if engine not in ENGINES or domain not in DOMAINS or not SUMMARY.is_file():
        return None
    row = public_report()[domain].get(engine)
    if not row:
        return None
    t = row["test"]
    if t["repeated"] == 0:
        return None
    actual = t["original"]
    fpr = actual["group_fpr"]
    note = (
        f"按指定领域、人类与模型各半测试，{t['n']:,} 份人类材料中误报了 {actual['human']:,} 份。"
        f"逐组检查全部材料，{t['groups']:,} 组中有 {actual['human_groups']:,} 组至少被误报一次（{fpr:.1%}）。"
        f"每组最多 {t['max']:,} 份。组由来源或任务划分，不等于作者人数。"
        "请保留包括未提示在内的所有读数，勿只挑最高分归因。"
    )
    return dict(
        groups=t["groups"],
        n=t["n"],
        maximum=t["max"],
        repeated=t["repeated"],
        false_alerts=actual["human"],
        affected_groups=actual["human_groups"],
        group_rate=fpr,
        note=note,
    )


def main():
    from .text_transfer import ARCHIVES

    results = {}
    pvals = {}
    for d in sorted(DOMAINS):
        results[d] = dict(primary(d))
        for e, record in results[d].items():
            test = record["test"]
            if "tail" in test:
                pvals[d, e] = test["tail"]
        print("domain", d, flush=True)
    if len(pvals) != 42:
        raise ValueError("Unexpected test family")
    for (d, e), v in adjusted(pvals).items():
        results[d][e]["test"]["holm"] = v
    outside = {}
    for name in sorted(ARCHIVES):
        outside[name] = external(name, results)
        print("archive", name, flush=True)
    summary = {
        k: macro(results, domains, e)
        for k, domains, e in (
            ("core", CORE, "lora"),
            ("all", DOMAINS, "lora"),
            ("lora", TEXT_DOMAINS, "lora"),
            ("direct", TEXT_DOMAINS, "direct"),
            ("review", TEXT_DOMAINS, "review"),
        )
    }
    save_json(SUMMARY, dict(domains=results, archives=outside, macro=summary, tests=len(pvals)))


if __name__ == "__main__":
    main()
