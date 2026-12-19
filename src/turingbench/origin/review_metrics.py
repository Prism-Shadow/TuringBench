"""Paired comparisons of issued alerts. Preserve ties, abstentions and source clusters."""

from __future__ import annotations

import numpy as np

from .common import uid
from .metrics import grouped_metrics, interval, weights

METRICS = ("coverage", "issued_fpr", "issued_tpr", "human_as_human", "model_as_human", "errors_per_input")


def fractions(y, decisions):
    y = np.asarray(y, dtype=int)
    if not len(y) or len(y) != len(decisions) or not set(decisions) <= {"human", "model", "uncertain"}:
        raise ValueError("Missing or invalid decisions")
    model = np.array([d == "model" for d in decisions])
    human = np.array([d == "human" for d in decisions])
    accepted = model | human
    all_rows = np.ones_like(accepted)
    events = np.column_stack(
        (
            accepted,
            model & (y == 0),
            model & (y == 1),
            human & (y == 0),
            human & (y == 1),
            accepted & (model != y),
        )
    )
    base = np.column_stack((all_rows, y == 0, y == 1, y == 0, y == 1, all_rows))
    return events, base


def cluster_rates(groups, events, base, draws=1000):
    """Bootstrap a vector of rates/paired differences, without expanding the resampled rows."""
    labels, index = np.unique(groups, return_inverse=True)
    g = len(labels)
    if len(events) != len(groups) or events.shape != base.shape or events.ndim != 2:
        raise ValueError("Rate shape")
    numerators = np.zeros((g, events.shape[1]))
    denominators = np.zeros_like(numerators)
    np.add.at(numerators, index, events)
    np.add.at(denominators, index, base)

    def ratio(a, b):
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)

    values = ratio(numerators.sum(axis=0), denominators.sum(axis=0))
    sample = None
    if g >= 2 and draws:
        sample = np.concatenate(
            [ratio(w @ numerators, w @ denominators) for w in weights(g, draws, uid(labels.tolist()))]
        )
    return values, sample


def rates(groups, events, base, names=METRICS, draws=1000):
    values, sample = cluster_rates(groups, events, base, draws)
    out = {k: float(v) if np.isfinite(v) else None for k, v in zip(names, values, strict=True)}
    dist = {}
    if sample is not None:
        dist = dict(zip(names, sample.T, strict=True))
        out["issued_interval"] = {k: interval(v) for k, v in dist.items()}
    return out, dist


def decisions(y, choices, groups, draws=1000):
    events, base = fractions(y, choices)
    result, dist = rates(groups, events, base, draws=draws)
    accepted = int(events[:, 0].sum())
    errors = int(events[:, -1].sum())
    result.update(accepted=accepted, errors=errors, selective_error=errors / accepted if accepted else None)
    return result, dist


def compare(y, labels_a, labels_b, groups, draws=1000):
    first, base = fractions(y, labels_a)
    second, _ = fractions(y, labels_b)
    return rates(groups, first.astype(int) - second, base, draws=draws)


def assess(y, probs, groups, high, choices, draws=1000):
    if len(set(y)) != 2:
        raise ValueError("A paired evaluation requires both sources")
    result, dist = grouped_metrics(y, probs, groups, {"high": high}, draws=draws)
    extra, sample = decisions(y, choices, groups, draws)
    return {**result, **extra}, {**dist, **sample}


def multiple(y, groups, columns, draws=1000):
    """If the same material is presented under several file histories, does it get flagged?"""
    if not columns or any(len(col) != len(y) for col in columns):
        raise ValueError("Mismatched exposure histories")
    positive = np.any([np.asarray(c) == "model" for c in columns], axis=0)
    negative = np.any([np.asarray(c) == "human" for c in columns], axis=0)
    real = np.asarray(y) == 0
    changed = (
        np.any([np.asarray(c) != np.asarray(columns[0]) for c in columns[1:]], axis=0)
        if len(columns) > 1
        else np.zeros_like(real)
    )
    events = np.column_stack(
        (real & positive, ~real & positive, real & negative, ~real & negative, positive & negative, changed)
    )
    all_rows = np.ones_like(real)
    base = np.column_stack((real, ~real, real, ~real, all_rows, all_rows))
    names = ("ever_fpr", "ever_tpr", "ever_human_correct", "ever_model_as_human", "opposite", "changed")
    result, dist = rates(groups, events, base, names, draws)
    result.update(n=len(y), groups=len(set(groups)), views=len(columns))
    return result, dist
