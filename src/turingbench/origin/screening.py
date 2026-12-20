"""Does ordering material by suspected origin find task failures within a fixed source?"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from . import challenge_eval as held
from . import extra_tests, predictions, transfer_review
from .catalog import RESULTS, matrix, save_json, schema
from .classify import artifacts
from .common import read, uid
from .decision import LABELS_ZH, decide, test_flags
from .evidence import calibrated
from .metrics import interval, weights

DRAWS = 2000
MIN_GROUPS = 20
PER_CLASS = 10
FRACTION = 0.2
CODE = "python"
HUMAN = "human"
VISUAL = {
    "poster": ("weak_ink", (0.05, 0.01, 0.1)),
    "slide-aesthetics": ("weak_ink", (0.05, 0.01, 0.1)),
    "web-ui": ("mobile_scroll", (0.05,)),
}
TEXT = {"copywriting": "unstated_fabric", "localization": "anchor_loss"}


def rank_summary(w, start, y):
    """Scores are descending. Each distinct score occupies one tie block starting at start."""
    bins = np.add.reduceat(w, start, axis=1)
    flagged = np.add.reduceat(w * y, start, axis=1)
    other = bins - flagged
    total = bins.sum(axis=1)
    issues = flagged.sum(axis=1)
    clean = total - issues
    # Half credit for an issue and a control in the same score block.
    lower = clean[:, None] - other.cumsum(axis=1) + 0.5 * other
    budget = total[:, None] * FRACTION
    remaining = budget - (bins.cumsum(axis=1) - bins)
    selected = np.minimum(bins, np.maximum(0.0, remaining)) / np.maximum(bins, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (lower * flagged).sum(axis=1) / (issues * clean)
        recall = (selected * flagged).sum(axis=1) / issues
    return np.column_stack((auc, recall))


def describe(rows, draws=DRAWS):
    """Rows are (group, requires inspection, origin score, origin decision)."""
    groups, y, p, verdict = zip(*sorted(rows, key=lambda x: -x[2]), strict=True)
    labels, who = np.unique(groups, return_inverse=True)
    y = np.asarray(y, dtype=int)
    g = len(labels)
    positive = len(np.unique(who[y == 1]))
    negative = len(np.unique(who[y == 0]))
    if not set(verdict) <= set(LABELS_ZH) or not set(y) <= {0, 1} or not all(0 <= v <= 1 for v in p):
        raise ValueError("Unusable screening inputs")
    alerts = np.asarray(verdict) == "model"
    counts = Counter(verdict)
    kept = int(y[alerts].sum())
    out = dict(
        n=len(y),
        groups=g,
        issues=int(y.sum()),
        issue_groups=positive,
        other_groups=negative,
        alerts=counts["model"],
        uncertain=counts["uncertain"],
        human=counts["human"],
        alerted_issues=kept,
        missed_issues=int(y.sum()) - kept,
    )
    if g < MIN_GROUPS or min(positive, negative) < PER_CLASS:
        return out
    start = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
    estimate = rank_summary(np.ones((1, len(y)), dtype=int), start, y)[0]
    samples = np.concatenate([rank_summary(w[:, who], start, y) for w in weights(g, draws, "origin-screen")])
    for j, key in enumerate(("issue_auc", "top_recall")):
        out[key] = float(estimate[j])
        out[key + "_interval"] = interval(samples[:, j])
        out[key + "_draws"] = int(np.isfinite(samples[:, j]).sum())
    return out


def pair_rank(candidates):
    high = [p for p, failure in candidates if failure]
    low = [p for p, failure in candidates if not failure]
    if not high or not low:
        return None
    return mean(int(a > b) + 0.5 * int(a == b) for a in high for b in low)


def same_question(groups, draws=DRAWS):
    # In both programming tasks there is one question per group.
    if len(groups) < MIN_GROUPS:
        return {"n": len(groups)}
    values = np.array([value for _, value in sorted(groups.items())])
    n = len(values)
    sims = np.concatenate([w @ values / n for w in weights(n, draws, "program-rank")])
    return dict(n=n, rate=float(values.mean()), interval=interval(sims))


def state(d, r, x, p):
    s, ref, settings, _ = artifacts(d)
    if d in TEXT or x is None:
        raise ValueError("Use the designated text reader")
    why = test_flags({"case": r["case"], "x": [x]}, 0, s, ref, settings["languages"])
    return decide(settings["lora"], p, p, why)[0]


def code(pop, matched):
    records = held.records(CODE)
    _, prob = held.probabilities(CODE, "lora", records)
    extra = {r["case"]: r for r in read(extra_tests.TABLE)}
    seen = set()
    for r in records:
        c, g, split = r["case"], r["group"], r["split"]
        tests = extra.pop(c)
        extra_tests.validate(tests)
        if g in seen or g != tests["group"] or split != tests["split"] or tests["original"] != r["status"]:
            raise ValueError("Inconsistent tests, sources or question grouping")
        seen.add(g)
        compare = {"failed": [], "assertion": []}
        for key in extra_tests.SOURCES:
            status = r["status"][key]
            source = r["model"] if key == "ai" else key
            p = prob[c, "x", key]
            decision = state(CODE, r, r["x"][key], p)
            measures = {"failed": status != "pass"}
            if status in ("pass", "assertion"):
                measures["assertion"] = status == "assertion"
            other = tests["extra"].get(key, {}).get("final")
            if other in ("pass", "conflict"):
                measures["conflict"] = other == "conflict"
            if key != HUMAN and bool(r["checks"][key]["failed"][1]) != measures["failed"]:
                raise ValueError("Inconsistent original failure flag")
            for k, issue in measures.items():
                pop[CODE, split, k, source].append((g, issue, p, decision))
                if key != HUMAN and k in compare:
                    compare[k].append((p, issue))
        for k, answers in compare.items():
            q = pair_rank(answers)
            if q is not None:
                matched[split, k][g] = q
    if extra:
        raise ValueError("Unmatched extra tests")


def text(pop):
    for d, metric in TEXT.items():
        corpus = {r["case"]: r for r in held.records(d)}
        for v in transfer_review.rows("held-" + d):
            r = corpus.pop(v["case"])
            if v["group"] != r["group"] or r["split"] != "test":
                raise ValueError("Inconsistent text assignment")
            if metric not in r["checks"]["ai"]:
                if any(metric in r["checks"][m] for m in held.MODELS):
                    raise ValueError("Inconsistent item eligibility")
                continue
            real = r["checks"]["ai"][metric][0]
            outcomes = {HUMAN: real}
            for m in held.MODELS:
                h, value = r["checks"][m][metric]
                if h != real:
                    raise ValueError("Unmatched historical text")
                outcomes[m] = value
            for m, value in outcomes.items():
                p, _, verdict = v["scores"]["native"][m]["review"]
                pop[d, "test", metric, m].append((r["group"], value > 0, p, verdict))
        if corpus:
            raise ValueError("Extra generated task")


def visual(pop):
    for d, (metric, cutoffs) in VISUAL.items():
        lookup = predictions.replay(d)
        cal = artifacts(d)[2]["lora"]
        for r in matrix(d, {"test"}):
            for i, source in enumerate((HUMAN, r["model"])):
                x = r["x"][i]
                p = calibrated(lookup[uid(predictions.VERSION, d, x)]["margin"], cal)
                verdict = state(d, r, x, p)
                for v in cutoffs:
                    mark = r["checks"][metric][i] > v
                    pop[d, "test", f"{metric}_over_{v:.0%}", source].append((r["group"], mark, p, verdict))


def write_csv(items):
    keys = list(dict.fromkeys(k for row in items for k in row if not k.endswith("_interval")))
    keys.extend(k + "_" + q for k in ("issue_auc", "top_recall") for q in ("lo", "hi"))
    with (RESULTS / "screening.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for item in items:
            r = dict(item)
            for k in ("issue_auc", "top_recall"):
                limits = r.pop(k + "_interval", None)
                if limits:
                    r[k + "_lo"], r[k + "_hi"] = limits
            w.writerow(r)


def main():
    sources = {**TEXT, **{k: v[0] for k, v in VISUAL.items()}, CODE: "failed"}
    if any(v in schema(d)["columns"] for d, v in sources.items()):
        raise ValueError("A task check appears in the detector inputs")
    pop, matched = defaultdict(list), defaultdict(dict)
    code(pop, matched)
    text(pop)
    visual(pop)
    rows = [
        dict(domain=d, split=s, check=k, source=m, **describe(items))
        for (d, s, k, m), items in sorted(pop.items())
    ]
    pairs = [dict(split=s, check=k, **same_question(data)) for (s, k), data in sorted(matched.items())]
    data = dict(
        draws=DRAWS,
        review_fraction=FRACTION,
        minimum=MIN_GROUPS,
        minimum_by_group=PER_CLASS,
        cohorts=rows,
        same_question=pairs,
    )
    save_json(RESULTS / "screening.json", data)
    write_csv(rows)
    print(len(rows), len(pairs), "within origin and within task")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        main()
