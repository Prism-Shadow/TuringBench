"""Matched check of proposed codes and the fragment evidence actually returned by two readers."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import archive_inputs as work
from . import archive_reader as reader
from . import archive_set as arc
from . import archive_study as study
from . import direct, evidence, metrics, segments, supervision, supervision_study
from .catalog import CORE, EXTRA, RESULTS, matrix, save_json
from .classify import artifacts

OUTPUT = RESULTS / "stability.json"
DRAWS = 2_000
DIRECTIONS = {"human": "against_model", "model": "for_model"}
KEYS = ("human", "ai")


def proposal(left, right):
    """Both-empty answers imply neither shared affirmative nor shared negative evidence."""
    for s in (left, right):
        codes = s.replace(evidence.EMPTY, "")
        if len(s) != 4 or not set(codes) <= set(evidence.CUES) or len(set(codes)) != len(codes):
            raise ValueError("Invalid signed proposal")
        if any(s[i] == evidence.EMPTY and s[i + 1] != evidence.EMPTY for i in (0, 2)):
            raise ValueError("Misplaced empty code")
    a, b = map(segments.signed, (left, right))
    return dict(
        exact=left == right,
        signed_set=a == b,
        both_empty=not a and not b,
        any_opposite=any((letter, -sign) in b for letter, sign in a),
        same_given_nonempty=a == b if a or b else None,
        overlap_given_nonempty=len(a & b) / len(a | b) if a or b else None,
    )


def seed_observations(engine, d):
    one, two = (supervision_study.load(engine, d, seed, "evidence") for seed in supervision.SEEDS)
    for row, x, y in zip(matrix(d, ["cal", "test"]), one, two, strict=True):
        if row["case"] != x["case"] or x["case"] != y["case"]:
            raise ValueError("Material changed between training seeds")
        if row["split"] != "test":
            continue
        for key in KEYS:
            a, b = x["scores"][key], y["scores"][key]
            v = proposal(a["codes"], b["codes"])
            if engine == "table" and v["any_opposite"]:
                raise ValueError("Table sign is fixed by the measurements")
            yield row["group"], v


def visible(item, cal):
    """Use actual presentation order, including the fallback after unconfirmed proposals."""
    n = item["parts"]
    if not 1 <= n <= segments.MAX_PARTS or len(item["removed"]) != (n if n > 1 else 0):
        raise ValueError("Invalid fragment count")
    pseudo = dict(parts=["fragment"] * n)
    for k, c in enumerate(item["codes"]):
        if c not in segments.available(pseudo, item["codes"][:k]):
            raise ValueError("Unavailable fragment")
    shown, _, check = direct.verified_reasons(
        pseudo, item["codes"], item["margin"], item["removed"], cal, 0.5
    )
    displayed = {v: [x["fragment"] for x in shown[t]] for v, t in DIRECTIONS.items()}
    effects = {
        evidence.CUES[j]: np.sign(z) for j, z in enumerate(check["deltas"]) if abs(z) >= segments.MIN_CHANGE
    }
    return displayed, effects


def paired(old, new, before, after, p, q):
    if before not in study.LABELS or after not in study.LABELS or not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("Invalid conclusion or probability")
    a, x = old
    b, y = new
    for direction, shown in ((before, a), (after, b)):
        if direction in DIRECTIONS and not shown[direction]:
            raise ValueError("Missing evidence for a conclusive outcome")
    agree = before == after and before in DIRECTIONS
    changed = before != after
    both = before in DIRECTIONS and after in DIRECTIONS
    transition = {
        f"{left}_to_{right}": (left, right) == (before, after)
        for left in study.LABELS
        for right in study.LABELS
    }
    return dict(
        same_conclusion=not changed,
        both_decisive=both,
        same_decisive=agree,
        opposite_conclusion=both and changed,
        changed_direction_given_decisive=changed if both else None,
        first_given_agreement=a[before][0] == b[before][0] if agree else None,
        disjoint_given_agreement=set(a[before]).isdisjoint(b[before]) if agree else None,
        changed_fragment_sign=any(x[k] != y[k] for k in x.keys() & y.keys()),
        absolute_probability_change=abs(p - q),
        **transition,
    )


def refit_observations(d):
    old = study.prior_reader(d)
    new = work.outputs(d)
    inputs = {k: artifacts(d)[:3] if k == "direct" else reader.reference(d) for k in study.ENGINES}
    settings = dict(direct=direct.artifacts(d)[0]["direct"], archive=reader.resources(d)[3])
    for r in arc.selected(d):
        if r["split"] != "test":
            continue
        for side, x in zip(KEYS, r["x"], strict=True):
            key = r["case"], side
            a, b = old[key], new[key]
            if (a["parts"], a["clipped"]) != (b["parts"], b["clipped"]):
                raise ValueError("Different segmentation for the same text")

            def run(item, engine):
                cal = settings[engine]
                (p, _, decision), _ = study.result(item, cal, *inputs[engine], x)
                return visible(item, cal), decision, p

            v, before, p = run(a, "direct")
            w, after, q = run(b, "archive")
            stats = paired(v, w, before, after, p, q)
            yield r["group"], stats


def resample(observations, draws):
    """Joint exponential group weights. Column 0 is numerator and column 1 the eligible count."""
    unit = defaultdict(list)
    names = None
    for g, items in observations:
        if names is None:
            names = tuple(items)
        if tuple(items) != names or not g:
            raise ValueError("Changed statistic or missing group")
        unit[g].append([(v, 1) if v is not None else (0, 0) for v in items.values()])
    if not unit:
        raise ValueError("No test items")
    totals = np.zeros((draws + 1, len(names), 2), float)
    active = {name: set() for name in names}
    n = 0
    for group in sorted(unit):
        n += len(unit[group])
        values = np.asarray(unit[group], float).sum(axis=0)
        for j, key in enumerate(names):
            if values[j, 1]:
                active[key].add(group)
        totals[0] += values
        w = metrics.rand("why-study-1", group).standard_exponential(draws)
        totals[1:] += w[:, None, None] * values
    if not np.isfinite(totals).all():
        raise ValueError("Nonfinite evidence check")
    return dict(fields=names, items=n, groups=set(unit), active=active, values=totals)


def share(values, groups):
    if len(groups) == 0:
        return dict(estimate=None, interval=None)
    if not np.isfinite(values).all():
        raise ValueError("Empty bootstrap denominator")
    ci = metrics.interval(values[1:]) if len(groups) > 1 else None
    return dict(estimate=float(values[0]), interval=ci)


def summarize(batches):
    first = next(iter(batches.values()))
    if not all(b["fields"] == first["fields"] for b in batches.values()):
        raise ValueError("Cannot mix designs")
    combined = sum(b["values"] for b in batches.values())
    output = {}
    for i, k in enumerate(first["fields"]):
        active = set().union(*(b["active"][k] for b in batches.values()))
        total, eligible = combined[0, i]
        eligible = int(eligible)
        rates = None
        pieces = []
        if eligible:
            rates = combined[:, i, 0] / combined[:, i, 1]
            for b in batches.values():
                x = b["values"][:, i]
                if x[0, 1]:
                    pieces.append(x[:, 0] / x[:, 1])
        value = share(rates, active)
        macro = share(np.mean(pieces, axis=0) if pieces else None, active)
        output[k] = dict(
            **value,
            total=float(total),
            eligible=eligible,
            groups=len(active),
            domain_mean=dict(domains=len(pieces), **macro),
        )
    return dict(
        items=sum(b["items"] for b in batches.values()),
        groups=len(set().union(*(b["groups"] for b in batches.values()))),
        metrics=output,
    )


def panel(tag, domains, observations, draws):
    batches = {}
    per_domain = {}
    for d in sorted(domains):
        b = resample(observations(d), draws)
        print(tag, d, b["items"], flush=True)
        batches[d] = b
        per_domain[d] = summarize({d: b})
    return dict(pooled=summarize(batches), domains=per_domain)


def main():
    results = {}
    for tag, domains in [("table-core", CORE), ("table-extra", EXTRA), ("direct", arc.DOMAINS)]:
        reader_name = tag.split("-")[0]
        results[tag] = panel(tag, domains, lambda d: seed_observations(reader_name, d), DRAWS)
    results["refit"] = panel("refit", arc.DOMAINS, refit_observations, DRAWS)
    save_json(OUTPUT, dict(draws=DRAWS, seeds=list(supervision.SEEDS), panels=results))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
