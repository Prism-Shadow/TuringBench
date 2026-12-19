"""Diagnostics conditional on the fitted reader. Test outcomes and diagnostics never enter its decisions."""

from __future__ import annotations

import math
from collections import Counter
from statistics import fmean

from . import bands
from . import counts as c
from . import counts_reader as reader
from .common import uid

PRIORS = (0.5, 0.1, 0.01)
BLOCKS = 10
RISK_FIELDS = ("fpr", "tpr", "correct_human", "reverse", "human_error", "model_error")


def split_keys(groups):
    names = sorted(set(groups), key=lambda g: (uid(c.VERSION, "omit", g), g))
    n = min(len(names), BLOCKS)
    return {g: i % n for i, g in enumerate(names)} if n > 1 else {}


def exclusions(calibration):
    """Store each omitted score only once. The development gate remains fixed."""
    from .metrics import calibrate

    rows = [(group, side, raw["chinese"]) for group, side, raw in calibration]
    if (
        not rows
        or len(rows) % 2
        or any(a[0] != b[0] or (a[1], b[1]) != (0, 1) for a, b in zip(rows[::2], rows[1::2], strict=True))
    ):
        raise ValueError("Need both sides of each calibration pair in its own group")
    groups = split_keys(g for g, _, _ in rows)
    blocks = []
    for i in sorted(set(groups.values())):
        omitted = {k for k, v in groups.items() if v == i}
        train = [(y, s) for g, y, s in rows if g not in omitted]
        drop = [s for g, y, s in rows if g in omitted]
        params = calibrate([y for y, _ in train], [s for _, s in train])
        blocks.append(dict(**params, groups=len(omitted), human=sorted(drop[::2]), model=sorted(drop[1::2])))
    return blocks


def reduced(cal):
    """Return ordinary calibration dictionaries, with ties and gate checks preserved."""
    parts = cal.get("omissions", [])
    if not parts:
        return []
    if (
        len(parts) != min(BLOCKS, cal["groups"])
        or sum(part["groups"] for part in parts) != cal["groups"]
        or any(
            part["groups"] < 1
            or len(part["human"]) != len(part["model"])
            or len(part["human"]) < part["groups"]
            for part in parts
        )
        or any(sorted(x for p in parts for x in p[k]) != cal[k] for k in c.DIRECTIONS)
    ):
        raise ValueError("Removed blocks must partition the complete calibration set")
    counts = {k: Counter(cal[k]) for k in c.DIRECTIONS}
    return [
        dict(
            n=cal["n"] - len(v["model"]),
            groups=cal["groups"] - v["groups"],
            slope=v["slope"],
            offset=v["offset"],
            dev_auc=cal["dev_auc"],
            **{k: sorted((counts[k] - Counter(v[k])).elements()) for k in c.DIRECTIONS},
        )
        for v in parts
    ]


def spread(observation, fittings, origin, prior=0.5, flags=()):
    if not fittings:
        return None
    trials = [reader.decide(observation, cal, prior, flags) for cal in fittings]
    values = [r["p"] for r in trials]
    changed = sum(r["direction"] != origin["direction"] for r in trials)
    return dict(
        n=len(values),
        low=min(values),
        high=max(values),
        changed=changed,
        max_change=max(abs(v - origin["p"]) for v in values),
        blocked=sum(bool(reader.gates(cal)) for cal in fittings),
        decisions=dict(Counter(r["direction"] for r in trials)),
    )


def describe(row):
    from .brief import percent

    if row is None:
        return ""
    a, b = percent(row["low"]), percent(row["high"])
    bounds = f"显示为 {a}" if a == b else f"为 {a} 至 {b}"
    gate = f"其中 {row['blocked']} 次校准或开发条件未达标。" if row["blocked"] else ""
    return (
        f"依次留出一块校准组重算 {row['n']} 次，估计{bounds}。"
        f"结论与原判不同 {row['changed']} 次，含暂缓判断。{gate}范围只反映这些删组试算。"
    )


def mixture(rates, prior):
    """Population expectations under label shift. No prevalent-class resampling."""
    if not 0 < prior < 1 or not all(0 <= rates[k] <= 1 for k in RISK_FIELDS):
        raise ValueError("Invalid weighted operating point")
    h = (1 - prior) * rates["fpr"]
    m = prior * rates["tpr"]
    return dict(
        **rates,
        prior=prior,
        coverage=h + m + (1 - prior) * rates["correct_human"] + prior * rates["reverse"],
        brier=(1 - prior) * rates["human_error"] + prior * rates["model_error"],
        per_thousand_false=1000 * h,
        per_thousand_true=1000 * m,
        alert_precision=m / (h + m) if h + m else None,
    )


def evaluate(domain, selected, cal):
    fittings = reduced(cal)
    if not fittings:
        raise ValueError("Insufficient calibration groups to run the diagnostic")
    decisions = {str(p): [Counter(), Counter()] for p in PRIORS}
    errors = {str(p): [[], []] for p in PRIORS}
    changes = []
    issued = 0
    changed = 0
    unstable = 0
    bins = [[] for _ in range(10)]
    n = len(selected)
    for pair in selected.values():
        for y, tag in enumerate(("H", "M")):
            row = pair[tag]
            obs = row["primary_obs"]
            origin = reader.decide(obs, cal)
            if (origin["p"], origin["direction"]) != row["chinese"][:2]:
                raise ValueError("Inconsistent primary decision")
            bins[bands.which(origin["p"])].append((row["group"], y, origin["p"], False))
            trial = spread(obs, fittings, origin)
            changes.append(trial["max_change"])
            swapped = trial["changed"] > 0
            changed += swapped
            if origin["direction"] != reader.ABSTAIN:
                issued += 1
                unstable += swapped
            for prior in PRIORS:
                result = origin if prior == 0.5 else reader.decide(obs, cal, prior)
                decisions[str(prior)][y][result["direction"]] += 1
                errors[str(prior)][y].append((result["p"] - y) ** 2)

    profiles = {}
    for prior in PRIORS:
        k = str(prior)
        h, m = decisions[k]
        hs, ms = errors[k]
        rates = dict(
            fpr=h["model"] / n,
            tpr=m["model"] / n,
            correct_human=h["human"] / n,
            reverse=m["human"] / n,
            human_error=fmean(hs),
            model_error=fmean(ms),
        )
        profiles[k] = dict(**mixture(rates, prior), counts=dict(human=dict(h), model=dict(m)))
    return dict(
        priors=profiles,
        sensitivity=dict(
            n=n * 2,
            folds=len(fittings),
            retained=[part["n"] for part in fittings],
            blocked=sum(bool(reader.gates(v)) for v in fittings),
            changed=changed,
            issued=issued,
            changes_among_issued=unstable,
            fraction_changed=changed / (2 * n),
            fraction_changed_among_issued=unstable / issued if issued else None,
            mean_max_change=fmean(changes),
            maximum=max(changes),
        ),
        bands=[bands.summarize(items, (c.VERSION, domain, i)) for i, items in enumerate(bins)],
    )


def summary(tests):
    profiles = {}
    for p in PRIORS:
        rates = {k: fmean(t["priors"][str(p)][k] for t in tests) for k in RISK_FIELDS}
        profiles[str(p)] = mixture(rates, p)
    rows = [t["sensitivity"] for t in tests]
    known = [r["fraction_changed_among_issued"] for r in rows if r["issued"]]
    drift = dict(
        **{k: sum(r[k] for r in rows) for k in ("n", "issued", "changed", "changes_among_issued")},
        **{k: fmean(r[k] for r in rows) for k in ("mean_max_change", "fraction_changed")},
        domains_issued=len(known),
        fraction_changed_among_issued=fmean(known) if known else None,
        maximum=max(r["maximum"] for r in rows),
    )
    return dict(priors=profiles, sensitivity=drift)


def band(profile, value, automatic=False):
    """For manual routing only. Never extrapolate a known-domain slice to automatic mode."""
    if automatic or "bands" not in profile:
        return None
    j = bands.which(value)
    return dict(
        reader="counts",
        routing=bands.KNOWN,
        low=j / 10,
        high=(j + 1) / 10,
        all=profile["bands"][j],
        script=None,
        script_only=None,
    )


def verify(test):
    """Standard library checks linking all summaries back to the untouched held-out sample."""
    rows = test["chinese"]
    n = test["pairs"]
    base = test["priors"]["0.5"]
    counts = test["sensitivity"]
    if (
        base["counts"] != rows["counts"]
        or any(not math.isclose(rows[k], base[k], abs_tol=1e-9) for k in ("fpr", "tpr", "coverage", "brier"))
        or counts["n"] != n * 2
        or not math.isclose(counts["issued"] / (n * 2), rows["coverage"], abs_tol=1e-9)
        or not 0 <= counts["changes_among_issued"] <= min(counts["issued"], counts["changed"])
        or sum(r["model"] for r in test["bands"] if r) != n
        or sum(r["human"] for r in test["bands"] if r) != n
    ):
        raise ValueError("Sensitivity and primary test disagree")
    for item in rows["calibration"]:
        score = test["bands"][item["bin"]]
        if (
            not score
            or score["n"] != item["n"]
            or not math.isclose(score["rate"], item["rate"], abs_tol=1e-10)
            or not math.isclose(score["mean_score"], item["pred"], abs_tol=1e-10)
        ):
            raise ValueError("Band audit failed")
