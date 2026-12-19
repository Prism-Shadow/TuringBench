"""Fit a low-dimensional placement reader. Entire early author set excluded by catalog identity."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import conference, conference_design, earlier_pages
from . import layout_score as s
from .catalog import save_json
from .common import uid
from .conference_eval import GENERATORS, GRID, choices

VARIANTS = ("full", "overlap", *GENERATORS)


def split(rows, earlier):
    # Assign the author once across both formats. Includes absent early files.
    later = {r["author"] for r in rows}
    order = sorted(later - set(earlier), key=lambda k: uid(s.VERSION, k))
    n = len(order)
    labels = {
        a: "train" if i < round(0.70 * n) else "cal" if i < round(0.85 * n) else "test"
        for i, a in enumerate(order)
    }
    labels.update({a: "test" for a in later.intersection(earlier)})
    return labels


def table(d, archive):
    decoded = {m: conference_design.outputs(d, m, archive) for m in GENERATORS}
    for r in archive.records(d):
        options, free = choices(r, decoded)
        # Keep all 32 random choices for the two stress controls, but they have no training weight.
        platforms = ["history", *[f"{m}_{j}" for m in GENERATORS for j in range(2)], "greedy"]
        grids = [
            *options["snapped"],
            *[q for m in GENERATORS for q in options[m]],
            *options["greedy"],
            *options["uniform"],
        ]
        platforms.extend(f"uniform_{j}" for j in range(len(options["uniform"])))
        pos = np.asarray(grids) / GRID * free
        if not np.array_equal(pos[0], s.snap(r)):
            raise ValueError("Grid mismatch on historical page")
        features = s.measures(r, pos)
        yield {
            **{k: r[k] for k in ("case", "group", "author", "page", "article", "year")},
            "vectors": dict(zip(platforms, features, strict=True)),
        }


def inputs(rows, variant):
    names = [
        "history",
        *[f"{m}_{j}" for m in GENERATORS if variant in ("full", "overlap", m) for j in range(2)],
    ]
    n = len(names) - 1
    x = np.array([r["vectors"][v] for r in rows for v in names])
    y = np.tile(np.r_[0, np.ones(n)], len(rows))
    w = np.tile(np.r_[1.0, np.full(n, 1.0 / n)], len(rows)) / (2 * len(rows))
    if not np.isclose(w.sum(), 1) or not np.isclose(w @ y, 0.5):
        raise ArithmeticError("Unbalanced layouts")
    return x, y, w


def fit(x, y, w, penalty, monotone=False):
    def objective(p):
        intercept, b = p[0], p[1:]
        logit = x @ b + intercept
        loss = w @ np.logaddexp(0.0, (1 - 2 * y) * logit) + 0.5 * penalty * (b @ b)
        delta = w * (expit(logit) - y)
        return float(loss), np.r_[delta.sum(), delta @ x + penalty * b]

    bounds = [(None, None), (0, None)] if monotone else None
    ans = minimize(
        objective,
        np.zeros(1 + x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(ftol=1e-15, gtol=1e-11, maxiter=500),
    )
    if not ans.success and np.linalg.norm(ans.jac, ord=np.inf) > 1e-7:
        raise ArithmeticError(ans.message)
    # A flat objective can meet the relative tolerance while the two libraries
    # still disagree in the eighth decimal. Polish the same optimum analytically.
    p = ans.x.copy()
    design = np.column_stack((np.ones(len(x)), x))
    ridge = np.diag(np.r_[0.0, np.full(x.shape[1], penalty)])
    if monotone and objective(np.zeros(2))[1][1] >= 0:
        # The two classes have equal total weight, hence at slope zero the intercept is zero.
        return np.zeros(2)
    for _ in range(4):
        grad = objective(p)[1]
        prob = expit(design @ p)
        h = design.T @ ((w * prob * (1 - prob))[:, None] * design) + ridge
        p -= np.linalg.solve(h, grad)
    if (monotone and p[1] < 0) or np.linalg.norm(objective(p)[1], ord=np.inf) > 1e-11:
        raise ArithmeticError("Placement fit failed to converge")
    return p


def fit_reader(train, cal, variant):
    x, y, w = inputs(train, variant)
    a, b, q = inputs(cal, variant)
    mean = w @ x
    sigma = np.sqrt(w @ ((x - mean) ** 2))
    sd = np.where(sigma < 1e-8, 1.0, sigma)
    z = (x - mean) / sd
    if variant == "overlap":
        z[:, 3:] = 0
    p = fit(z, y, w, 0.02)
    t = (a - mean) / sd @ p[1:] + p[0]
    offset, slope = fit(t[:, None], b, q, 0.001, True)
    params = dict(
        mean=mean.tolist(),
        scale=sd.tolist(),
        columns=list(s.NAMES),
        intercept=float(p[0]),
        coefficients=p[1:].tolist(),
        offset=float(offset),
        slope=float(slope),
        bias=float(offset + slope * p[0]),
        w=(slope * p[1:]).tolist(),
    )
    maxima = defaultdict(lambda: -float("inf"))
    for r in cal:
        k = r["author"]
        maxima[k] = max(maxima[k], s.contributions(params, r["vectors"]["history"])[1])
    params["maxima"] = sorted(maxima.values())
    return params


def sizes(rows):
    return dict(
        pages=len(rows),
        files=len({r["group"] for r in rows}),
        authors=len({r["author"] for r in rows}),
        years=dict(Counter(str(r["year"]) for r in rows)),
    )


def partition():
    _, earlier = earlier_pages.metadata()
    held = {r["author"] for r in earlier}
    later = {d: conference.records(d) for d in conference_design.DOMAINS}
    return split([x for v in later.values() for x in v], held), held


def build():
    membership, held = partition()
    report = dict(
        version=s.VERSION,
        labels=s.LABELS,
        excluded=len(held.intersection(membership)),
        domains={},
        splits={},
        membership=membership,
    )
    with threadpool_limits(1):
        for d in conference_design.DOMAINS:
            rows = list(table(d, conference))
            sets = {k: [r for r in rows if membership[r["author"]] == k] for k in ("train", "cal", "test")}
            if any(r["author"] in held for r in sets["train"] + sets["cal"]):
                raise ValueError("External author in fit")
            report["splits"][d] = {k: sizes(v) for k, v in sets.items()}
            print(d, report["splits"][d], flush=True)
            report["domains"][d] = {tag: fit_reader(sets["train"], sets["cal"], tag) for tag in VARIANTS}
    save_json(s.FILE, report)


if __name__ == "__main__":
    build()
