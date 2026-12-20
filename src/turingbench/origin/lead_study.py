"""Recompute assessor disagreements and test source scores separately on archived news leads."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from statistics import mean

import numpy as np

from . import leads, review_metrics
from .catalog import save_json
from .group_alerts import adjusted
from .public_review import summary

DRAW = 2000
H = leads.HUMAN


def exact_tail(votes):
    """Exact two-sided sign-flip distribution on document-level integer vote differences."""
    if not votes or any(not isinstance(x, int) or abs(x) > 3 for x in votes):
        raise ValueError("Expected integers in [-3, 3]")
    target = abs(sum(votes))
    if not target:
        return 1.0
    mass = [1]
    offset = n = 0
    for step in (abs(k) for k in votes if k):
        out = [0] * (len(mass) + 2 * step)
        for i, w in enumerate(mass):
            if w:
                out[i] += w
                out[i + 2 * step] += w
        offset += step
        mass = out
        n += 1
    if sum(mass) != 1 << n:
        raise ValueError("Lost probability mass")
    return sum(w for i, w in enumerate(mass) if abs(i - offset) >= target) / (1 << n)


def assessed(rows, category, name, primary=False, draws=DRAW):
    stats = []
    differences = []
    for row in rows:
        a, b = (row["summary"][s] for s in (H, name))
        if any(r["workers"] != 3 or not 0 <= r[category] <= 3 for r in (a, b)):
            raise ValueError("Need three votes")
        av, bv = a[category], b[category]
        differences.append(bv - av)
        w = {}
        for key, h, m in (
            ("vote", av / 3, bv / 3),
            ("majority", int(av >= 2), int(bv >= 2)),
            ("shared", int(a[category + "_shared"]), int(b[category + "_shared"])),
        ):
            w[key + "_human"] = h
            w[key + "_model"] = m
            w[key + "_difference"] = m - h
        stats.append(w)
    out = summary([r["case"] for r in rows], stats, draws)
    out["differences"] = {str(x): differences.count(x) for x in range(-3, 4)}
    if primary:
        out["p"] = exact_tail(differences)
    return out


def ratings(rows, draws=DRAW):
    full = [r for r in rows if r["complete"]]
    clean = [r for r in full if not any(s["mixed"] for s in r["summary"].values())]
    filtered = [r for r in rows if r["detector"] == "included"]
    if not 0 < len(filtered) <= len(full) or len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Bad cohort")
    output = {}
    pvals = {}
    for key, cohort in (("primary", full), ("without_mixed", clean), ("reader", filtered)):
        evidence = {}
        for category in leads.CATEGORIES:
            evidence[category] = {}
            for name in leads.MODELS:
                out = assessed(cohort, category, name, key == "primary", draws)
                if key == "primary":
                    pvals[category, name] = out["p"]
                evidence[category][name] = out
        output[key] = evidence
    for (category, name), p in adjusted(pvals).items():
        output["primary"][category][name]["holm"] = p
    followup = {}
    for name in leads.SOURCES:
        values = [r["summary"][name]["followup"] for r in rows]
        enough = [v for v in values if v["yes"] + v["no"] == 3]
        followup[name] = dict(
            observed=sum(sum(v.values()) > 0 for v in values),
            complete_nonempty=len(enough),
            no_majority=sum(v["no"] >= 2 for v in enough),
            yes_majority=sum(v["yes"] >= 2 for v in enough),
            null=sum(v["NULL"] for v in values),
            assessments=sum(sum(v.values()) for v in values),
        )
    if followup[H]["observed"] != 0:
        raise ValueError("Followup should concern generated summaries only")
    return dict(draws=draws, analyses=output, followup=followup)


def rank_versions(versions, scores, category):
    """Compare model versions of a single story; do not use a human score as a predictor."""
    candidates = []
    for one, two in combinations(leads.MODELS, 2):
        a, b = versions[one], versions[two]
        if a[category] == b[category]:
            continue
        higher, lower = (one, two) if a[category] > b[category] else (two, one)
        record = {}
        for metric in ("detector", "units", "new_terms", "new_pairs"):
            values = scores if metric == "detector" else {k: versions[k][metric] for k in (one, two)}
            diff = values[higher] - values[lower]
            record[metric] = 1 if diff > 0 else 0 if diff < 0 else 0.5
        candidates.append(record)
    if not candidates:
        return 0, {}
    return len(candidates), {k: mean(r[k] for r in candidates) for k in candidates[0]}


def contrasts(valid, probs, category, draws=DRAW):
    groups = []
    values = []
    total = 0
    for r in valid:
        n, stats = rank_versions(r["summary"], probs[r["case"]], category)
        if not n:
            continue
        groups.append(r["case"])
        total += n
        values.append(
            {
                **stats,
                **{k + "_minus_detector": v - stats["detector"] for k, v in stats.items() if k != "detector"},
            }
        )
    return dict(summary(groups, values, draws), pairs=total)


def identify(rows, draws=DRAW):
    from . import short_inputs, short_study, writing

    valid = [r for r in rows if r["detector"] == "included"]
    readings = short_inputs.inputs(leads.KEY, leads.CACHE, leads.signature())
    cases = [r["case"] for r in valid]
    if set(readings) != {(c, m) for c in cases for m in leads.SOURCES} or any(
        set(v) != set(leads.VIEWS) for v in readings.values()
    ):
        raise ValueError("Mismatched available leads")
    counts = {}
    comparisons = {}
    for view in leads.VIEWS:
        estimates = {}
        coverage = {}
        for m in leads.SOURCES:
            domains = Counter()
            decisions = Counter()
            short = clipped = 0
            for c in cases:
                item = readings[c, m][view]
                domain = item["domain"]
                if domain not in writing.TEXT_DOMAINS or len(item["codes"]) != 4:
                    raise ValueError("Unknown route")
                p, high, label, _ = short_study.evaluate("review", domain, item, item["confidence"])
                estimates[c, m] = p, high, label
                decisions[label] += 1
                domains[domain] += 1
                short += int(item["desc"][0] < 12)
                clipped += int(item["clipped"])
            coverage[m] = dict(domains=dict(domains), decisions=dict(decisions), short=short, clipped=clipped)
        tests = {}
        for m in leads.MODELS:
            values = [estimates[c, k] for c in cases for k in (H, m)]
            p, high, labels = zip(*values, strict=True)
            scores, _ = review_metrics.assess(
                [0, 1] * len(cases), p, [c for c in cases for _ in range(2)], np.asarray(high), labels, draws
            )
            if scores["real"] != len(cases) or scores["groups"] != len(cases):
                raise ValueError("Unpaired lead study")
            tests[m] = scores
        by_case = {c: {k: estimates[c, k][0] for k in leads.MODELS} for c in cases}
        ranks = {k: contrasts(valid, by_case, k, draws) for k in leads.CATEGORIES}
        counts[view] = coverage
        comparisons[view] = dict(scores=tests, rank=ranks)
    return dict(n=len(valid), draws=draws, readings=counts, diagnostics=comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ratings-only", action="store_true")
    a = p.parse_args()
    items = leads.records()
    save_json(leads.OUT / "ratings.json", ratings(items))
    if not a.ratings_only:
        save_json(leads.OUT / "identification.json", identify(items))
