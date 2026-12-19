"""Frozen numerical ledger on full-document revisions and out-of-domain news with automatic routing."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import mean

import numpy as np

from . import passage_inputs, public_text, review_metrics
from . import passages as p
from .catalog import load_json, save_json, sha256
from .passage_study import DRAWS, review
from .public_review import summary


@lru_cache(maxsize=12)
def cfg(d):
    data = load_json(p.CAL / f"{d}.json")
    if data["version"] != p.VERSION or data["weights"] != sha256(p.MODEL / "adapter_model.safetensors"):
        raise ValueError("Wrong calibration model")
    return data


def observed(name):
    values = {r["case"]: r for r in passage_inputs.recorded(name)}
    for row in public_text.records(name):
        r = values.pop(row["case"])
        examples = r["views"]["native"]
        if r["group"] != row["group"] or set(examples) != set(row["checks"]):
            raise ValueError("Unmatched external material")
        for v in examples.values():
            if [b - a for a, b in p.ranges(v["units"])] != [n for n, _ in v["parts"]]:
                raise ValueError("Mismatched window lengths")
            if name == "edits" and v["domain"] != "abstract":
                raise ValueError("Unexpected edit route")
            v.update(report=review(v, cfg(v["domain"])))
        yield dict(row, items=examples)
    if values:
        raise ValueError("Unknown papers or news")


def position(v):
    spans = v["positions"]
    if spans is None:
        return None
    if len(spans) != len(v["parts"]) or any(not 0 <= t <= n or not n for n, t in spans):
        raise ValueError("Inconsistent edits")
    ratios = [t / n for n, t in spans]
    if not ratios or max(ratios) == min(ratios):
        return None
    raw = [max(-p.CLIP, min(p.CLIP, z)) for _, z in v["parts"]]
    effects = p.score(v["parts"])[1]
    result = dict(random=mean(ratios), first=ratios[0], last=ratios[-1])
    for prefix, scores in (("margin", raw), ("weighted", effects)):
        concordance = []
        for i, j in combinations(range(len(spans)), 2):
            if ratios[i] != ratios[j]:
                prod = (ratios[i] - ratios[j]) * (scores[i] - scores[j])
                concordance.append(1.0 if prod > 0 else 0.0 if prod < 0 else 0.5)
        top = mean(x for x, s in zip(ratios, scores, strict=True) if s == max(scores))
        result[prefix + "_top"] = top
        result[prefix + "_top_over_random"] = top - mean(ratios)
        result[prefix + "_match"] = mean(concordance)
    return result


def localize(rows, draws):
    authors = {}
    papers = defaultdict(list)
    skipped = Counter()
    for r in rows:
        if authors.setdefault(r["paper"], r["group"]) != r["group"]:
            raise ValueError("Changed author")
        for key, v in r["items"].items():
            if key == "v0":
                continue
            metrics = position(v)
            if metrics is None:
                skipped["unaligned" if v["positions"] is None else "constant"] += 1
            else:
                papers[r["paper"]].append(metrics)
    values = [{k: mean(item[k] for item in group) for k in group[0]} for group in papers.values()]
    return dict(
        skipped=dict(skipped),
        versions=sum(map(len, papers.values())),
        **summary([authors[key] for key in papers], values, draws),
    )


def edits(rows, draws):
    by_model = []
    stages = []
    for model in public_text.ENGLISH:
        selected = [v for v in rows if v["model"] == model]
        by_model.append(dict(model=model, **localize(selected, draws)))
        for i, name in enumerate(public_text.STAGES):
            values = []
            for r in selected:
                v = r["items"][f"v{i}"]["report"]
                base = r["items"]["v0"]["report"]
                prev = r["items"][f"v{max(0, i - 1)}"]["report"]
                values.append(
                    dict(
                        probability=v["probability"],
                        change=v["probability"] - base["probability"],
                        human=int(v["decision"] == "human"),
                        model=int(v["decision"] == "model"),
                        uncertain=int(v["decision"] == "uncertain"),
                        fraction=r["checks"][f"v{i}"]["fraction"],
                        decreased=int(v["probability"] < prev["probability"]),
                    )
                )
            stages.append(
                dict(
                    model=model,
                    step=i,
                    operation=name,
                    **summary([r["group"] for r in selected], values, draws),
                )
            )
    return dict(alignment=by_model, combined=localize(rows, draws), stages=stages, draws=draws)


def news(rows, draws):
    humans = []
    comparisons = []
    for topic in ("all", *public_text.CATEGORIES.values()):
        subset = [v for v in rows if topic == "all" or v["topic"] == topic]
        group = [r["group"] for r in subset]
        items = [r["items"]["human"] for r in subset]
        outcomes, _ = review_metrics.decisions(
            [0] * len(items), [v["report"]["decision"] for v in items], group, draws
        )
        humans.append(
            dict(
                topic=topic,
                n=len(items),
                groups=len(set(group)),
                routes=dict(Counter(v["domain"] for v in items)),
                **outcomes,
            )
        )
    for cohort in ("available", "all_nine"):
        for m in public_text.CHINESE:
            pairs = [
                r
                for r in rows
                if m in r["items"] and (cohort == "available" or set(public_text.CHINESE) <= set(r["items"]))
            ]
            items = [r["items"][k] for r in pairs for k in ("human", m)]
            groups = [r["group"] for r in pairs for _ in range(2)]
            results, _ = review_metrics.assess(
                [0, 1] * len(pairs),
                [v["report"]["probability"] for v in items],
                groups,
                np.asarray([cfg(v["domain"])["high"] for v in items]),
                [v["report"]["decision"] for v in items],
                draws,
            )
            comparisons.append(
                dict(
                    model=m, cohort=cohort, routes=dict(Counter(v["domain"] for v in items[1::2])), **results
                )
            )
    return dict(humans=humans, comparisons=comparisons, draws=draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=public_text.UNITS)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    study = edits if args.source == "edits" else news
    output = study(list(observed(args.source)), args.draws)
    save_json(p.OUTPUT / (args.source + ".json"), output)
    print(args.source, output.get("combined", {}).get("n", len(output.get("comparisons", []))), flush=True)
