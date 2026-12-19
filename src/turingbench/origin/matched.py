"""Matched ranking and complete decisions when the same human material faces multiple generators."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import score_shift
from .catalog import RESULTS, save_json
from .common import dump
from .metrics import rand, roc

HOME = RESULTS / "matched"
DRAWS = 2000
VERSION = "same-question-1"
TAGS = ("all_above", "all_below", "mixed", "all_equal", "ties_at_end")
HUMAN = score_shift.HISTORICAL
KEYS = ("human", "uncertain", "model")


def review(name, external):
    from . import transfer_review

    for r in transfer_review.rows(name):
        if r["split"] != ("external" if external else "test"):
            continue
        values = {}
        for view, by_source in r["scores"].items():
            values[view] = {k: (s["review"][0], s["review"][2]) for k, s in by_source.items()}
        yield (r["case"], r["group"], values)


def counts(d):
    from . import counts_infer, counts_reader

    _, info, _ = counts_reader.resources(d)
    settings = info["parameters"]["chinese"]
    pool = {}
    for row, cells, group, _ in counts_infer.checked(d):
        if row["split"] != "test":
            continue
        point = counts_reader.observed(cells, row["output"])["chinese"]
        result = counts_reader.decide(point, settings)
        g, r = pool.setdefault(row["case"], (group, {}))
        k = {"H": HUMAN, "M": score_shift.ORIGINAL}.get(row["tag"], row["tag"])
        if k in r or g != group:
            raise ValueError("Misaligned count sample")
        r[k] = (result["p"], result["direction"])
    for case, (group, values) in pool.items():
        yield case, group, {"native": values}


def collect(engine):
    from . import transfer_review
    from .text_transfer import ARCHIVES

    for name, domain in sorted(transfer_review.SETTINGS.items()):
        external = name in ARCHIVES
        if external and engine == "counts":
            continue
        source = review(name, external) if engine == "review" else counts(domain)
        sides = score_shift.FRESH if external else score_shift.SOURCES
        omitted = Counter()
        panel = {}
        seen = set()
        for case, g, views in source:
            if (
                case in seen
                or not g
                or set(views) - {"native", "equal"}
                or not set(views["native"]) <= set(sides)
            ):
                raise ValueError("Unknown, incomplete or repeated case")
            seen.add(case)
            if set(views["native"]) != set(sides):
                omitted.update(set(sides) - set(views["native"]))
                continue
            if "equal" in views and set(views["equal"]) != set(sides):
                raise ValueError("Shortened version lost an arm")
            panel[case] = (g, views)
        if not panel:
            raise ValueError("No complete rows")
        card = dict(
            domain=domain,
            external=external,
            models=sides[1:],
            total=len(seen),
            missing=dict(omitted),
            omitted=len(seen) - len(panel),
            n=len(panel),
            equal=sum("equal" in z for _, z in panel.values()),
        )
        yield name, card, panel


def reference(h, m):
    """Take entire generated bundles or independent questions, each against a random historical item."""
    h = np.asarray(h)
    m = np.asarray(m)
    n = len(h)
    scores = []
    order = np.sort(h)
    for column in m.T:
        v = (order.searchsorted(column, "left") + order.searchsorted(column, "right")) / (2 * n)
        scores.append(float(v.mean()))
    full = np.mean(order.searchsorted(m.min(axis=1), side="left") / n)
    independent = np.ones(n)
    for column in m.T:
        independent *= 1 - np.sort(column).searchsorted(h, side="right") / n
    y = np.repeat([0, 1], n)
    return dict(
        auc=float(np.mean(scores)),
        per_model=scores,
        minimum_auc=roc(y, np.concatenate((h, m.min(axis=1)))),
        min_strict_unpaired=float(full),
        independent=float(np.mean(independent)),
    )


def measures(scores, decisions):
    scores = np.asarray(scores, float)
    decisions = np.asarray(decisions)
    if (
        scores.ndim != 2
        or scores.shape[1] < 3
        or scores.shape != decisions.shape
        or not len(scores)
        or not np.isin(decisions, KEYS).all()
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("Inconsistent panel")
    h, m = scores[:, 0], scores[:, 1:]
    comparison = np.sign(m - h[:, None]).astype(int)
    low, high = comparison.min(axis=1), comparison.max(axis=1)
    tie = (comparison == 0).any(axis=1)
    win = (comparison + 1) * 0.5
    mean = win.mean(axis=1)
    worst = win.min(axis=1)
    flags = decisions[:, 0]
    generations = decisions[:, 1:]
    detected = (generations == "model").sum(axis=1)
    missed = (generations == "human").sum(axis=1)
    count = m.shape[1]
    observed = dict(
        paired=mean,
        minimum=worst,
        penalty=worst - mean,
        all_above=low > 0,
        all_below=high < 0,
        mixed=low * high == -1,
        all_equal=(low == 0) & (high == 0),
        ties_at_end=low * high == 0,
        tie=tie,
        human_flag=flags == "model",
        history_ok=flags == "human",
        avg_alert=detected / count,
        all_alerts=detected == count,
        any_alert=detected > 0,
        any_false_human=missed > 0,
        all_false_human=missed == count,
        opposite=(missed > 0) & (detected > 0),
        reversed=(flags == "model") & (missed > 0),
        complete=(flags == "human") & (detected == count),
        abstained=(decisions == "uncertain").any(axis=1),
    )
    # A tie at one end is exclusive of equality across the entire row.
    observed["ties_at_end"] &= ~observed["all_equal"]
    for j in range(count + 1):
        observed[f"detected_{j}"] = detected == j
        observed[f"higher_{j}"] = (comparison > 0).sum(axis=1) == j
    if not np.all(sum(observed[k].astype(int) for k in TAGS) == 1):
        raise ArithmeticError("Nonexclusive direction counts")
    extra = reference(h, m)
    extra["paired_per_model"] = win.mean(axis=0).tolist()
    return observed, extra


def materialize(rows, models, view):
    choices = [q[view] for _, q in rows]
    labels = (HUMAN, *models)
    scores = [[item[name][0] for name in labels] for item in choices]
    outcomes = [[item[name][1] for name in labels] for item in choices]
    return measures(scores, outcomes)


def compact(data, groups, weights):
    labels, local = weights
    names = tuple(data)
    clusters, idx = np.unique([labels[g] for g in groups], return_inverse=True)
    base = np.column_stack([data[k] for k in names] + [np.ones(len(groups))])
    parts = np.zeros((len(clusters), base.shape[1]))
    np.add.at(parts, idx, base)
    mat = local[:, clusters] @ parts
    table = mat[:, :-1] / mat[:, -1:]
    summary = dict(
        n=len(groups),
        groups=len(clusters),
        estimates=dict(zip(names, base[:, :-1].mean(axis=0).tolist(), strict=True)),
        counts={k: int(v.sum()) for k, v in data.items() if v.dtype == bool},
        equal_group=dict(zip(names, (parts[:, :-1] / parts[:, -1:]).mean(axis=0).tolist(), strict=True)),
    )
    return summary, dict(zip(names, table.T, strict=True))


def intervals(samples):
    return {k: score_shift.interval(row) for k, row in samples.items()}


def delta(observed, base):
    stats, draws = observed
    ref, previous = base
    if (stats["n"], stats["groups"]) != (ref["n"], ref["groups"]):
        raise ValueError("Paired change must use identical questions")
    change = {k: draws[k] - previous[k] for k in draws}
    shifts = {k: v - ref["estimates"][k] for k, v in stats["estimates"].items()}
    return dict(n=ref["n"], groups=ref["groups"], estimates=shifts, interval=intervals(change)), change


def single(panel, arms, view, weights):
    block = list(panel.values())
    metrics, extra = materialize(block, arms, view)
    details, samples = compact(metrics, [g for g, _ in block], weights)
    details["interval"] = intervals(samples)
    details["reference"] = extra
    details["models"] = arms
    return details, samples


def all_views(panel, arms, engine, weights):
    results = dict(native=single(panel, arms, "native", weights))
    if engine == "review":
        keep = {case: item for case, item in panel.items() if "equal" in item[1]}
        if keep:
            results["matched"] = single(keep, arms, "native", weights)
            results["equal"] = single(keep, arms, "equal", weights)
            results["difference"] = delta(results["equal"], results["matched"])
    return results


def combine(selection):
    if len(selection) != 12:
        raise ValueError("Missing text domains")
    recorded = [r for r, _ in selection]
    values = [q for _, q in selection]
    keys = recorded[0]["estimates"]
    avg = {k: float(np.mean([item["estimates"][k] for item in recorded])) for k in keys}
    weighted = {k: np.mean([item[k] for item in values], axis=0) for k in keys}
    summary = dict(
        domains=len(recorded), n=sum(r["n"] for r in recorded), estimates=avg, interval=intervals(weighted)
    )
    if "reference" in recorded[0]:
        ref = {
            k: float(np.mean([r["reference"][k] for r in recorded]))
            for k in ("auc", "minimum_auc", "min_strict_unpaired", "independent")
        }
        summary.update(
            reference=ref, counts={k: sum(r["counts"][k] for r in recorded) for k in recorded[0]["counts"]}
        )
    return summary


def trace(card, panel):
    labels = (HUMAN, *card["models"])
    data = []
    for case, (_, versions) in sorted(panel.items()):
        sample = dict(case=case)
        for mode, scores in versions.items():
            p = [scores[k][0] for k in labels]
            votes = "".join(scores[k][1][0] for k in labels)
            sample[mode] = dict(p=p, choices=votes)
        data.append(sample)
    return dict(sources=labels, items=data)


def publish(engine, draws=DRAWS):
    if engine not in score_shift.PANELS:
        raise ValueError("Unsupported reader")
    panels = list(collect(engine))
    labels = {
        g: j for j, g in enumerate(sorted({g for name, card, items in panels for g, _ in items.values()}))
    }
    weights = labels, rand(VERSION, engine).exponential(size=(draws, len(labels)))
    output = {}
    macros = {}
    for name, card, panel in panels:
        comparisons = {"held": score_shift.FRESH[1:]}
        if not card["external"]:
            comparisons["all"] = score_shift.SOURCES[1:]
        report = dict(meta=card)
        for kind, arms in comparisons.items():
            rows = all_views(panel, arms, engine, weights)
            report[kind] = {k: value[0] for k, value in rows.items()}
            if not card["external"]:
                for view, result in rows.items():
                    macros.setdefault((kind, view), []).append(result)
        output[name] = report
        print(engine, name, card["n"], card["equal"], flush=True)
    save = {name: trace(card, items) for name, card, items in panels}
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / (engine + "-scores.json")).write_text(dump(save) + "\n", encoding="utf8", newline="\n")
    aggregates = {}
    for (key, view), items in macros.items():
        aggregates.setdefault(key, {})[view] = combine(items)
    save_json(
        HOME / (engine + ".json"),
        dict(version=VERSION, engine=engine, draws=draws, archives=output, macro=aggregates),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", choices=score_shift.PANELS)
    with threadpool_limits(1):
        publish(cli.parse_args().engine)
