"""Sensitivity to changing historical evidence, holding model and operating policy fixed."""

from __future__ import annotations

from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import CORE, DOMAINS, RESULTS, load_json, matrix, save_json, sha256
from .metrics import rand
from .period import BASE, POLICIES, SUMMARY, excluded
from .reliability import KEYS, Scores, bounds, scores
from .writing import TEXT_DOMAINS

OUT = BASE / "scores.json"
ENGINES = ("lora", "reference", "direct", "review")
PANELS = {"core": CORE, "combined": DOMAINS, "text": sorted(TEXT_DOMAINS)}
DRAWS = 2000


def published(domain, engine):
    if engine == "review":
        data = load_json(RESULTS / "short-text" / (domain + ".json"))["scores"]
        (row,) = (r for r in data if (r["engine"], r["view"], r["split"]) == ("review", "native", "test"))
        return row
    data = load_json(RESULTS / ("direct" if engine == "direct" else "domains") / (domain + ".json"))
    (row,) = (r for r in data if (r["engine"], r["kind"], r["split"]) == (engine, "main", "test"))
    return row


def review(domain, primary):
    from .transfer_review import rows

    lookup = {row["case"]: row for row in rows("held-" + domain) if row["split"] == "test"}
    groups = []
    probabilities = []
    flags = []
    thresholds = set()
    for r in primary:
        record = lookup.pop(r["case"])
        if record["group"] != r["group"]:
            raise ValueError("Different test group")
        groups.append(r["group"])
        for source in ("human", "ai"):
            p, high, label = record["scores"]["native"][source]["review"]
            probabilities.append(p)
            thresholds.add(high)
            flags.append(label)
    if lookup or len(thresholds) != 1 or not set(flags) <= {"model", "human", "uncertain"}:
        raise ValueError("Unexpected review result")
    labels = np.array(flags).reshape(-1, 2)
    return Scores(
        [],
        np.empty(0),
        groups,
        np.array(probabilities).reshape(-1, 2),
        labels == "model",
        labels != "uncertain",
        thresholds.pop(),
        published(domain, "review"),
    )


def describe(primary, mask):
    rows = [r for r, m in zip(primary, mask, strict=True) if m]
    return dict(
        pairs=len(rows), groups=len({r["group"] for r in rows}), languages=Counter(r["lang"] for r in rows)
    )


def point(v, keep):
    if not keep.any():
        return None
    sample = v.weighted(keep[None, :])[0]
    return dict(zip(KEYS, sample.tolist(), strict=True))


def contrast(v, keep, w):
    if keep.shape != (len(v.groups),) or not keep.any() or keep.all() or w.shape[1] != len(v.groups):
        raise ValueError("Expected a proper nonempty retained subset")
    before = v.fixed()["by_pair"]
    after = point(v, keep)
    difference = {k: after[k] - before[k] for k in KEYS}
    step = max(1, 200000 // len(v.groups))
    values = np.concatenate(
        [
            v.weighted(block * keep) - v.weighted(block)
            for i in range(0, len(w), step)
            for block in [w[i : i + step]]
        ]
    )
    return dict(
        all=before,
        retained=after,
        excluded=point(v, ~keep),
        difference=difference,
        difference_interval=bounds(values),
    ), values


def equal_domain(engines, panels, baselines, evaluations, simulated):
    result = {}
    for panel, domains in panels.items():
        report = {}
        for engine in engines:
            if any((d, engine) not in baselines for d in domains):
                continue
            before = np.array([[baselines[d, engine][k] for k in KEYS] for d in domains])
            post = before.copy()
            delta = np.zeros((DRAWS, len(KEYS)))
            for i, d in enumerate(domains):
                if d in evaluations:
                    values = evaluations[d]["engines"][engine]["retained"]
                    post[i] = [values[k] for k in KEYS]
                    delta += simulated[d, engine]

            def mean(table):
                return dict(zip(KEYS, table.mean(axis=0).tolist(), strict=True))

            report[engine] = dict(
                domains=len(domains),
                all=mean(before),
                retained=mean(post),
                difference=mean(post - before),
                difference_interval=bounds(delta / len(domains)),
            )
        result[panel] = report
    return result


def summary():
    numbers = load_json(SUMMARY)["policies"]
    masks = {policy: excluded(policy) for policy in POLICIES}
    changed = {
        d
        for d in DOMAINS
        if numbers["all"]["pairs"][d]["splits"]["test"] != numbers["archive"]["pairs"][d]["splits"]["test"]
    }
    if not changed <= TEXT_DOMAINS:
        raise ValueError("Unexpected affected domains")
    samples = {d: matrix(d, ["test"]) for d in sorted(changed)}
    groups = sorted({r["group"] for records in samples.values() for r in records})
    index = {g: i for i, g in enumerate(groups)}
    weights = rand("chronology-groups").standard_exponential((DRAWS, len(groups)))
    baselines = {
        (d, engine): published(d, engine)
        for d in DOMAINS
        for engine in ENGINES
        if engine in ("lora", "reference") or d in TEXT_DOMAINS
    }
    result = {}
    cache = {}
    for policy in POLICIES[1:]:
        evaluations = {}
        simulated = {}
        for d, primary in samples.items():
            keep = np.array([r["case"] not in masks[policy] for r in primary])
            if keep.sum() != numbers[policy]["pairs"][d]["splits"]["test"]:
                raise ValueError("Wrong retained partition")
            if keep.all():
                continue
            expected_groups = [r["group"] for r in primary]
            w = weights[:, [index[g] for g in expected_groups]]
            engines = {}
            for engine in ENGINES:
                if (d, engine) not in cache:
                    cache[d, engine] = review(d, primary) if engine == "review" else scores(d, engine)
                v = cache[d, engine]
                if v.groups != expected_groups:
                    raise ValueError("Rows reordered")
                engines[engine], simulated[d, engine] = contrast(v, keep, w)
            evaluations[d] = dict(
                all=describe(primary, np.ones_like(keep)),
                retained=describe(primary, keep),
                excluded=describe(primary, ~keep),
                engines=engines,
            )
            print(policy, d, len(keep), int(keep.sum()), flush=True)
        curves = equal_domain(ENGINES, PANELS, baselines, evaluations, simulated)
        result[policy] = dict(changed=evaluations, macro=curves)
        print(policy, "review", curves["text"]["review"]["retained"], flush=True)
    save_json(OUT, dict(selection=sha256(SUMMARY), draws=DRAWS, affected_groups=len(groups), policies=result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        summary()
