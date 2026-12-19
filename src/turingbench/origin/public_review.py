"""Group-aware analysis of external news, revision trajectories and fragment localization."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from . import public_text as source
from . import review_metrics, segments
from .catalog import save_json
from .evidence import CUES

DRAW = 1000


def summary(groups, records, draws=DRAW):
    if not len(groups) == len(records) > 0:
        raise ValueError("No comparable groups")
    keys = sorted({k for r in records for k in r})
    x = np.asarray([[r.get(k, np.nan) for k in keys] for r in records], float)
    keep = np.isfinite(x)
    rates, _ = review_metrics.rates(groups, np.where(keep, x, 0.0), keep, keys, draws)
    bands = rates.pop("issued_interval", {})
    return dict(
        n=len(groups),
        groups=len(set(groups)),
        valid=dict(zip(keys, keep.sum(axis=0).tolist(), strict=True)),
        means=rates,
        interval=bands,
    )


def number_metrics(h, m):
    if h["title"] != m["title"]:
        raise ValueError("Mismatched headline measurement")
    v = {}
    if h["title"]:
        a = h["retained"] == h["title"]
        b = m["retained"] == m["title"]
        v.update(
            human_all=a,
            model_all=b,
            change_all=int(b) - int(a),
            human_some=h["retained"] > 0,
            model_some=m["retained"] > 0,
        )
    for key in ("new_years", "units"):
        v.update({f"human_{key}": h[key], f"model_{key}": m[key], f"change_{key}": m[key] - h[key]})
    return v


def contents(rows, draws=DRAW):
    scores = []
    for m in source.CHINESE:
        for cohort in ("available", "all_nine"):
            pairs = [
                r for r in rows if m in r["checks"] and (cohort == "available" or len(r["checks"]) == 10)
            ]
            observations = [number_metrics(r["checks"]["human"], r["checks"][m]) for r in pairs]
            scores.append(
                dict(cohort=cohort, model=m, **summary([r["group"] for r in pairs], observations, draws))
            )
    return scores


def usage(items):
    return {
        "routes": dict(Counter(r["domain"] for r in items)),
        "clipped": sum(r["clipped"] for r in items),
        "flags": dict(Counter(k for r in items for k in r["results"]["review"][3])),
    }


def news(rows, draws=DRAW):
    report = []
    humans = []
    for view in ("native", "prefix"):
        for topic in ("all", *source.CATEGORIES.values()):
            part = [
                r for r in rows if (r["topic"] == topic or topic == "all") and view in r["items"]["human"]
            ]
            group = [r["group"] for r in part]
            items = [r["items"]["human"][view] for r in part]
            for e in ("direct", "review"):
                verdict = [v["results"][e][2] for v in items]
                vals, _ = review_metrics.decisions([0] * len(part), verdict, group, draws)
                humans.append(
                    dict(
                        view=view,
                        topic=topic,
                        reader=e,
                        n=len(part),
                        groups=len(set(group)),
                        usage=usage(items),
                        **vals,
                    )
                )
        for cohort in ("available", "all_nine"):
            for model in source.CHINESE:
                pairs = [
                    r
                    for r in rows
                    if view in r["items"]["human"]
                    and view in r["items"].get(model, {})
                    and (cohort == "available" or all(view in r["items"].get(m, {}) for m in source.CHINESE))
                ]
                ordered = [r["items"][k][view] for r in pairs for k in ("human", model)]
                group = [r["group"] for r in pairs for _ in range(2)]
                for e in ("direct", "review"):
                    scores, thresholds, labels, _ = zip(*(r["results"][e] for r in ordered), strict=True)
                    vals, _ = review_metrics.assess(
                        [0, 1] * len(pairs), scores, group, np.asarray(thresholds), labels, draws
                    )
                    report.append(
                        dict(
                            view=view,
                            model=model,
                            reader=e,
                            cohort=cohort,
                            generators=usage(ordered[1::2]),
                            **vals,
                        )
                    )
            print("analysis", view, cohort, flush=True)
    return dict(humans=humans, comparisons=report, draws=draws)


def localization(v, counts):
    if counts is None:
        return None
    if len(counts) != v["parts"] or any(not 0 <= n <= total or total <= 0 for total, n in counts):
        raise ValueError("Incorrect segment lengths")
    ratios = [n / total for total, n in counts]
    if max(ratios) == min(ratios):
        return None
    audit = segments.checks(v["codes"], v["margin"], v["removed"])
    delta = audit["deltas"]
    if len(delta) != len(counts):
        raise ValueError("Incomplete perturbations")
    scores = []
    for i, j in combinations(range(len(delta)), 2):
        if ratios[i] == ratios[j]:
            continue
        prod = (ratios[i] - ratios[j]) * (delta[i] - delta[j])
        scores.append(1 if prod > 0 else 0 if prod < 0 else 0.5)
    initial = segments.signed(v["codes"])
    proposal = [i for i in range(len(delta)) if (CUES[i], 1) in initial]
    # Match direct.verified_reasons: prioritize verified proposals, then the largest remaining effects.
    displayed = sorted(
        [i for i, value in enumerate(delta) if value >= segments.MIN_CHANGE],
        key=lambda i: (i not in proposal, -delta[i]),
    )[:2]
    best = max(delta)
    max_length = max(a for a, _ in counts)
    null = mean(ratios)
    ans = dict(
        random=null,
        match=mean(scores),
        match_over_chance=mean(scores) - 0.5,
        first=ratios[0],
        last=ratios[-1],
        longest=mean(x for x, (n, _) in zip(ratios, counts, strict=True) if n == max_length),
        top=mean(x for x, d in zip(ratios, delta, strict=True) if d == best),
    )
    if proposal:
        ans["proposed"] = mean(ratios[i] for i in proposal)
    if displayed:
        ans["displayed"] = mean(ratios[i] for i in displayed)
    # Additional control for longer spans being more likely to include an edit.
    # The maximum deletion effect can be non-positive.
    ans["positive_maximum"] = float(best >= segments.MIN_CHANGE)
    for k in ("top", "displayed", "proposed"):
        if k in ans:
            ans[k + "_over_longest"] = ans[k] - ans["longest"]
    for k in ("first", "last", "longest", "top", "proposed", "displayed"):
        if k in ans:
            ans[k + "_over_random"] = ans[k] - null
    return ans


def position_metrics(rows, draws=DRAW):
    papers = defaultdict(list)
    authors = {}
    skipped = Counter()
    for r in rows:
        authors[r["paper"]] = r["group"]
        for key, views in r["items"].items():
            if key == "v0":
                continue
            spans = r["checks"][key]["positions"]
            v = localization(views["native"], spans)
            if v is None:
                skipped["unaligned" if spans is None else "constant"] += 1
            else:
                papers[r["paper"]].append(v)
    values = []
    versions = Counter()
    for observations in papers.values():
        keys = sorted({k for v in observations for k in v})
        values.append({k: mean(r[k] for r in observations if k in r) for k in keys})
        for v in observations:
            versions.update(v.keys())
    return dict(
        skipped=dict(skipped), versions=dict(versions), **summary([authors[q] for q in papers], values, draws)
    )


def trajectory(rows, draws):
    """Post-hoc within-paper check, conditioning on a measured increase in edit coverage."""
    cohorts = source.ENGLISH[:3]
    common = set.intersection(*({r["paper"] for r in rows if r["model"] == m} for m in cohorts))
    if not common:
        raise ValueError("No common revision base")
    out = []
    for model in source.ENGLISH:
        for arm in ("all", "matched"):
            if arm == "matched" and model not in cohorts:
                continue
            part = [r for r in rows if r["model"] == model and (arm == "all" or r["paper"] in common)]
            if len(part) != len({r["paper"] for r in part}):
                raise ValueError("Duplicated edited abstract")
            for j, op in enumerate(source.STAGES):
                records = []
                for r in part:
                    a, b = f"v{max(0, j - 1)}", f"v{j}"
                    u, v = (r["items"][k]["native"] for k in (a, b))
                    prev, now = (r["checks"][k] for k in (a, b))
                    p = u["results"]["review"][0]
                    q, _, label, _ = v["results"]["review"]
                    row = dict(
                        ratio=now["fraction"],
                        probability=q,
                        change=q - p,
                        review_alert=label == "model",
                        uncertain=label == "uncertain",
                        truncation=v["clipped"],
                        up=now["fraction"] > prev["fraction"],
                        fall=q < p,
                        capped=u["clipped"] or v["clipped"],
                    )
                    if row["up"]:
                        row["fall_if_up"] = q < p
                        row["raw_fall_if_up"] = v["margin"] < u["margin"]
                        if not row["capped"]:
                            row["fall_if_up_unclipped"] = q < p
                        if now["positions"] and prev["positions"]:

                            def fraction(data):
                                return sum(n for _, n in data) / sum(n for n, _ in data)

                            if fraction(now["positions"]) > fraction(prev["positions"]):
                                row["fall_if_both_up"] = q < p
                    records.append(row)
                counts = {
                    k: sum(int(x.get(k, 0)) for x in records)
                    for k in (
                        "fall",
                        "up",
                        "fall_if_up",
                        "fall_if_up_unclipped",
                        "fall_if_both_up",
                        "review_alert",
                        "uncertain",
                        "truncation",
                    )
                }
                out.append(
                    dict(
                        model=model,
                        step=j,
                        operation=op,
                        cohort=arm,
                        counts=counts,
                        **summary([r["group"] for r in part], records, draws),
                    )
                )
    return out


def edit_metrics(rows, draws=DRAW):
    results = []
    alignment = []
    for m in source.ENGLISH:
        part = [r for r in rows if r["model"] == m]
        group = [r["group"] for r in part]
        alignment.append(dict(model=m, **position_metrics(part, draws)))
        for index, operation in enumerate(source.STAGES):
            name = f"v{index}"
            for engine in ("direct", "review"):
                observations = []
                for r in part:
                    checks = r["checks"][name]
                    v = r["items"][name]["native"]
                    p, _, label, _ = v["results"][engine]
                    prev = r["items"][f"v{max(index - 1, 0)}"]["native"]["results"][engine][0]
                    base = r["items"]["v0"]["native"]["results"][engine][0]
                    entry = dict(
                        probability=p,
                        model=label == "model",
                        human=label == "human",
                        uncertain=label == "uncertain",
                        fraction=checks["fraction"],
                        change=p - base,
                        clipped=v["clipped"],
                    )
                    if index:
                        entry.update(reversed=p < prev, tie=p == prev, step=p - prev, increased=p > base)
                    if counts := checks["positions"]:
                        entry["visible_fraction"] = sum(n for _, n in counts) / sum(w for w, _ in counts)
                    observations.append(entry)
                results.append(
                    dict(
                        model=m,
                        step=index,
                        operation=operation,
                        reader=engine,
                        **summary(group, observations, draws),
                    )
                )
    return dict(
        stages=results,
        localization=alignment,
        combined=position_metrics(rows, draws),
        draws=draws,
        trajectory=trajectory(rows, draws),
    )


def evaluate(name, draws=DRAW):
    from .public_score import scored

    if name == "checks":
        return contents(source.records("news"), draws)
    rows = list(scored(name))
    if name == "news":
        return news(rows, draws)
    return edit_metrics(rows, draws)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("checks", "news", "edits"))
    study = parser.parse_args().study
    with threadpool_limits(1):
        out = evaluate(study)
        save_json(source.REPORT / (study + ".json"), out)
