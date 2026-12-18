"""Disaggregate primary reading metrics by language, then audit the application's script-specific routes."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import automatic, bands, reliability, short_inputs, short_study, transfer_review
from .catalog import RESULTS, load_json, matrix, save_json, sha256
from .challenge_files import MODELS
from .classify import artifacts, input_flags
from .common import read
from .decision import decide
from .evidence import calibrated, score
from .metrics import interval, rand
from .writing import TEXT_DOMAINS

HOME = RESULTS / "languages"
SUMMARY = HOME / "by-language.json"
CONTEXT = HOME / "by-script.json"
DRAWS = 2000
TEXT = sorted(TEXT_DOMAINS)
LANGS = ("en", "zh")
PROFILES = bands.PROFILES


def transfer(d, primary):
    archive = load_json(RESULTS / "text-transfer/assessment" / ("held-" + d + ".json"))["test"]
    expected = {r["model"]: r for r in archive if r["engine"] == "review" and r["view"] == "native"}
    lookup = {r["case"]: r for r in transfer_review.rows("held-" + d) if r["split"] == "test"}
    ordered = [lookup.pop(r["case"]) for r in primary]
    if lookup or any(r["group"] != row["group"] for r, row in zip(ordered, primary, strict=True)):
        raise ValueError("Changed test set")
    for model in ("ai", *MODELS):
        series = [r["scores"]["native"][name]["review"] for r in ordered for name in ("human", model)]
        p, high, decisions = zip(*series, strict=True)
        if len(set(high)) != 1 or not set(decisions) <= {"human", "model", "uncertain"}:
            raise ValueError("Unexpected paired decisions")
        labels = np.array(decisions).reshape(-1, 2)
        yield (
            "review" if model == "ai" else model,
            reliability.Scores(
                [],
                np.empty(0),
                [r["group"] for r in ordered],
                np.array(p).reshape(-1, 2),
                labels == "model",
                labels != "uncertain",
                high[0],
                expected[model],
            ),
        )


def wins(human, model):
    """Count all cross-side orderings in half-points, including ties."""
    h = np.sort(human)
    return int(np.searchsorted(h, model, "left").sum() + np.searchsorted(h, model, "right").sum())


def ordering(p, language):
    cells = {}
    overall = equal = same = matched = 0
    langs = sorted(set(language))
    for m in langs:
        for h in langs:
            positive = p[language == m, 1]
            reference = p[language == h, 0]
            points = wins(reference, positive)
            n = len(positive) * len(reference)
            cells[m + "_vs_" + h] = dict(comparisons=n, twice_points=points, auc=points / (2 * n))
            overall += points
            if m == h:
                same += points
                matched += n
                equal += points / (2 * n)
    if overall != wins(p[:, 0], p[:, 1]):
        raise ValueError("Cross-language decomposition changed the AUC")
    return dict(
        cells=cells,
        comparisons=len(p) ** 2,
        auc=overall / (2 * len(p) ** 2),
        matched=matched,
        within=same / (2 * matched),
        equal=equal / len(langs),
    )


def weighted(v, w):
    step = max(1, 100000 // len(v.groups))
    return np.concatenate([v.weighted(w[i : i + step]) for i in range(0, len(w), step)])


def summarize(v, language, w):
    language = np.asarray(language)
    keys = sorted(set(language))
    if not set(keys) <= set(LANGS) or len(language) != len(v.groups):
        raise ValueError("Invalid language coverage")
    original = v.fixed()["by_pair"]
    order = ordering(v.p, language)
    if abs(order["auc"] - original["auc"]) > 1e-9:
        raise ValueError("Unexpected AUC")
    groups = np.array(v.groups)
    unweighted = weighted(v, w)[:, 0]
    per_language = {}
    shares = []
    auc = []
    for code in keys:
        ix = language == code
        names, where, multiplicity = np.unique(groups[ix], return_inverse=True, return_counts=True)
        local = reliability.Scores(
            [], np.empty(0), groups[ix].tolist(), v.p[ix], v.issued[ix], v.covered[ix], v.high, {}
        )
        points = local.weighted(np.stack([np.ones(sum(ix)), 1 / multiplicity[where]]))
        boot = weighted(local, w[:, ix])
        key = code + "_vs_" + code
        if abs(points[0, 0] - order["cells"][key]["auc"]) > 1e-9:
            raise ValueError("Wrong within-language score")
        per_language[code] = dict(
            pairs=int(ix.sum()),
            groups=len(names),
            effective_groups=float(ix.sum() ** 2 / (multiplicity @ multiplicity)),
            human_group_alerts=reliability.summarize_groups(groups[ix].tolist(), v.issued[ix]),
            by_pair=dict(zip(reliability.KEYS, points[0].tolist(), strict=True)),
            by_group=dict(zip(reliability.KEYS, points[1].tolist(), strict=True)),
            interval=reliability.bounds(boot),
            human_flags=int(v.issued[ix, 0].sum()),
            model_flags=int(v.issued[ix, 1].sum()),
            model_as_human=int((v.covered[ix, 1] & ~v.issued[ix, 1]).sum()),
        )
        shares.append(w[:, ix].sum(axis=1) ** 2)
        auc.append(boot[:, 0])
    draws = {"within": np.average(auc, axis=0, weights=shares), "equal": np.mean(auc, axis=0)}
    for key, values in draws.items():
        order[key + "_change"] = order[key] - order["auc"]
        order[key + "_interval"] = interval(values - unweighted) if len(keys) > 1 else None
    return dict(primary=original, languages=per_language, order=order)


def tables():
    """Regroup the original, independent routing cache by *predicted* domain only after scoring."""
    data = list(automatic.inputs())
    meta = load_json(RESULTS / "automatic-cache.json")
    if meta["fingerprint"] != automatic.fingerprints(data) or meta["sha256"] != sha256(automatic.CACHE):
        raise ValueError("Stale automatic cache")
    cache = {r["id"]: r["margin"] for r in read(automatic.CACHE)}
    for item in data:
        if item["kind"] != "text" or item["split"] != "test":
            continue
        d = item["predicted"]
        if d not in TEXT_DOMAINS:
            raise ValueError("Unexpected non-text prediction in frozen test set")
        s, ref, config, _ = artifacts(d)
        flags = input_flags(item["vec"], s, ref, config, item["confidence"], item["script"])
        labels = {}
        for engine, z in (("lora", cache[item["id"]]), ("reference", score(ref, item["vec"]))):
            p = calibrated(z, config[engine])
            labels[engine] = decide(config[engine], p, p, flags)[0]
        yield (item["case"], item["y"]), labels


def composition(observations):
    result = {}
    for i, name in enumerate(("human", "model")):
        rows = [(g, v, misroute) for y, g, v, misroute in observations if y == i]
        groups = Counter(g for g, _, _ in rows)
        issued = {g for g, v, _ in rows if v == "model"}
        result[name] = dict(
            n=len(rows),
            groups=len(groups),
            effective_groups=len(rows) ** 2 / sum(v * v for v in groups.values()) if rows else 0.0,
            max_group=max(groups.values(), default=0),
            flagged_groups=len(issued),
            wrong_domain=sum(m for g, v, m in rows),
            decisions=dict(Counter(v for g, v, m in rows)),
        )
    return result


def crosscheck_routes(d, profile, series):
    if profile in ("review", "direct"):
        data = load_json(RESULTS / "short-text" / (d + ".json"))["scores"]
        (original,) = (r for r in data if (r["engine"], r["split"], r["view"]) == (profile, "test", "auto"))
    else:
        data = load_json(RESULTS / "automatic.json")
        (original,) = (r for r in data if (r["domain"], r["engine"], r["split"]) == (d, profile, "test"))
    primary = composition(series)
    for src, key in (("human", "issued_fpr"), ("model", "issued_tpr")):
        r = primary[src]
        if abs(r["decisions"].get("model", 0) / r["n"] - original[key]) > 1e-10:
            raise ValueError("Route alert count mismatch")
    if (
        len(series) != original["n"]
        or sum(v != "uncertain" for y, g, v, m in series) != original["accepted"]
        or sum(int(m and v != "uncertain") for y, g, v, m in series) != original["wrong_domain_issued"]
    ):
        raise ValueError("Route coverage mismatch")


def contexts(collected):
    result = {}
    for d in TEXT:
        current = {}
        for profile, binned in bands.report(d).items():
            current[profile] = {}
            for mode, subsets in binned.items():
                current[profile][mode] = {}
                for script, bins in subsets.items():
                    if script == "all":
                        continue
                    rows = collected.pop((d, profile, mode, script))
                    stats = composition(rows)
                    for name in ("human", "model"):
                        if stats[name]["n"] != sum(item[name] for item in bins if item):
                            raise ValueError("Original script bins differ from publication")
                    if sum(t["wrong_domain"] for t in stats.values()) != sum(
                        item["wrong_domain"] for item in bins if item
                    ):
                        raise ValueError("Wrong script or domain prediction")
                    current[profile][mode][script] = stats
        result[d] = current
    if collected:
        raise ValueError("Unmatched observations")
    return result


def routes(d, primary, values, route, by_table, collected):
    cache = short_inputs.inputs(d)
    auto = defaultdict(list)
    mismatches = Counter()
    for index, row in enumerate(primary):
        for y in (0, 1):
            point = row["case"], y
            actual = route[point]
            script = actual["script"]
            pred = actual["predicted"]
            if script != row["lang"]:
                mismatches[("model" if y else "human")] += 1
            if pred not in TEXT_DOMAINS:
                raise ValueError("Unexpected route")
            decisions = by_table.pop(point)
            for name in ("direct", "review"):
                decisions[name] = short_study.evaluate(
                    name, pred, cache[point]["auto"], actual["confidence"]
                )[2]
            for profile in PROFILES:
                v = values[profile]
                label = "model" if v.issued[index, y] else "human" if v.covered[index, y] else "uncertain"
                collected[d, profile, bands.KNOWN, script].append((y, row["group"], label, False))
                obs = (y, row["group"], decisions[profile], pred != d)
                collected[pred, profile, bands.AUTO, script].append(obs)
                auto[profile].append(obs)
    for profile in PROFILES:
        crosscheck_routes(d, profile, auto[profile])
    return mismatches


def summary():
    by_table = dict(tables())
    route = short_inputs.routes()
    results = {}
    collected = defaultdict(list)
    for d in TEXT:
        primary = matrix(d, ["test"])
        groups = [r["group"] for r in primary]
        language = [r["lang"] for r in primary]
        labels, ix = np.unique(groups, return_inverse=True)
        w = rand("by-language", d).standard_exponential((DRAWS, len(labels)))[:, ix]
        values = {k: reliability.scores(d, k) for k in PROFILES if k != "review"}
        values.update(transfer(d, primary))
        if any(v.groups != groups for v in values.values()):
            raise ValueError("Different primary groups")
        result = {name: summarize(v, language, w) for name, v in values.items()}
        mismatches = routes(d, primary, values, route, by_table, collected)
        results[d] = dict(pairs=len(primary), groups=len(labels), profiles=result, script_differs=mismatches)
        print(d, len(primary), dict(mismatches), flush=True)
    if by_table:
        raise ValueError("Extra automatic scores")
    save_json(CONTEXT, contexts(collected))
    save_json(SUMMARY, dict(domains=results, draws=DRAWS, context_sha256=sha256(CONTEXT)))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        summary()
