"""One-step comparisons at recorded states of two historical points tasks."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtr

SETTINGS = ("published", "empirical_scale")
WIDTH = 100
HORIZON = 10
EPS = 1e-8
SLACK = 0.025


def params(task, setting):
    if task not in (1, 2) or setting not in SETTINGS:
        raise ValueError("Unknown game")
    if setting == "published":
        return (10.0, 0.0, 10.0) if task == 1 else (100.0, 100.0, 10.0)
    return (1.0, 0.0, 1.0) if task == 1 else (64.0, 64.0, 1.0)


def variance(prior, noise, n):
    return noise * prior / (noise + n * prior)


def position(task, setting, observed):
    p, q, noise = params(task, setting)
    a, b = observed
    u, v = variance(p, noise, len(a)), variance(q, noise, len(b))
    diff = (u * sum(a) - v * sum(b)) / noise
    sd = math.sqrt(u + v)
    return diff, sd


def smooth(values, sd, grid, step, remaining):
    """Expected continuation after sampling, with linear / zero asymptotes outside the grid."""
    if sd == 0 or not remaining:
        return values
    extent = math.ceil(9 * sd / step)
    index = np.arange(-extent, extent + 1)
    kernel = np.exp(-0.5 * (index * step / sd) ** 2)
    kernel /= kernel.sum()
    upper = (grid[-1] + np.arange(1, extent + 1) * step) * remaining
    padded = np.concatenate((np.zeros(extent), values, upper))
    return fftconvolve(padded, kernel, mode="valid")


class Bellman:
    """Numerically solve the remaining trials. No learned parameters or observed choices are fitted."""

    def __init__(self, task, setting, step):
        self.task = task
        self.setting = setting
        p, q, noise = params(task, setting)
        size = round(WIDTH / step)
        self.grid = np.arange(-size, size + 1) * step
        self.gaps = {}
        sd = []
        for v in (p, q):
            sd.append([math.sqrt(variance(v, noise, n) - variance(v, noise, n + 1)) for n in range(HORIZON)])
        after = {i: np.zeros_like(self.grid) for i in range(HORIZON + 1)}
        for seen in reversed(range(HORIZON)):
            left = HORIZON - 1 - seen
            current = {}
            for i in range(seen + 1):
                j = seen - i
                x = self.grid + smooth(after[i + 1], sd[0][i], self.grid, step, left)
                y = smooth(after[i], sd[1][j], self.grid, step, left)
                self.gaps[i, j] = x - y
                current[i] = np.maximum(x, y)
            after = current

    def gap(self, na, nb, delta):
        if abs(delta) > WIDTH or (na, nb) not in self.gaps:
            raise ValueError("Off-grid comparison")
        return float(np.interp(delta, self.grid, self.gaps[na, nb]))


def pick(gap):
    return 1.0 if gap > EPS else 0.0 if gap < -EPS else 0.5


def predictions(table, observed):
    a, b = observed
    diff, sd = position(table.task, table.setting, observed)
    advantage = table.gap(len(a), len(b), diff)
    direction = pick(advantage) if min(abs(diff), abs(advantage)) >= SLACK and diff * advantage < 0 else None
    return dict(
        difference=diff,
        sd=sd,
        z=abs(diff) / sd,
        myopic=pick(diff),
        posterior=float(ndtr(diff / sd)),
        dynamic=pick(advantage),
        gap=advantage,
        probe=direction,
    )


def opportunity(mu_a_minus_b, p):
    """Mean reward forgone on this single recorded state."""
    if not 0 <= p <= 1:
        raise ValueError("Unexpected choice")
    return max(0, mu_a_minus_b) - p * mu_a_minus_b
