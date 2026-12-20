"""Within-page and pooled ranking, plus false warnings on complete historical slide decks."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import conference, conference_design, earlier_pages
from . import layout_score as s
from .catalog import load_json, save_json, sha256
from .layout_fit import GENERATORS, partition, sizes, table
from .metrics import rand

DRAWS = 2000
DEST = conference.REPORT / "layout-check"
MODELS = {m: [m + "_0", m + "_1"] for m in GENERATORS}
BOTH = sum(MODELS.values(), [])
SCENARIOS = dict(
    both=BOTH,
    **MODELS,
    forward=BOTH[::2],
    backward=BOTH[1::2],
    greedy=["greedy"],
    uniform=[f"uniform_{j}" for j in range(32)],
)


def preference(left, right):
    return np.greater(left, right) * 1.0 + np.equal(left, right) * 0.5


def rates(history, candidates, weights):
    """Rows are resampled together with every system and order on that page."""
    baseline = np.asarray(history, float)
    new = np.asarray(candidates, float)
    if baseline.ndim != 1 or new.ndim != 2 or len(new) != len(baseline) or weights.shape[1] != len(new):
        raise ValueError("Unpaired comparison")
    # Compare each new page to all historical pages, then restrict to its own edition.
    pair = preference(new[:, :, None], baseline[None, None, :]).mean(axis=1)
    own = np.diag(pair)
    squared = 0.5 * (expit(baseline) ** 2 + ((1.0 - expit(new)) ** 2).mean(axis=1))
    draws = dict(auc=((weights @ pair) * weights).sum(axis=1), paired=weights @ own, brier=weights @ squared)
    return {
        k: dict(point=float(v[0]), ci=np.quantile(v[1:], [0.025, 0.975]).tolist()) for k, v in draws.items()
    }


def weights_for(rows, d, stage):
    _, author = np.unique([r["author"] for r in rows], return_inverse=True)
    a = rand(s.VERSION, d, stage).exponential(size=(DRAWS, 1 + int(author.max())))
    a = np.vstack([np.ones(len(rows)), a[:, author]])
    return a / a.sum(axis=1, keepdims=True)


def warnings(rows, alert):
    if len(alert) != len(rows):
        raise ValueError("Missing layout")
    return dict(
        cases=len(rows),
        pages=int(sum(alert)),
        files=len({r["group"] for r, a in zip(rows, alert, strict=True) if a}),
        authors=len({r["author"] for r, a in zip(rows, alert, strict=True) if a}),
    )


def performance(rows, params, scenarios, weights):
    historical = [s.evaluate_one(params, r["vectors"]["history"]) for r in rows]
    old = [v["score"] for v in historical]
    out = dict(
        history=warnings(rows, [v["alert"] for v in historical]),
        calibration_authors=len(params["maxima"]),
        conditions={},
    )
    needed = sorted({k for keys in scenarios.values() for k in keys})
    all_rows = [{k: s.evaluate_one(params, r["vectors"][k]) for k in needed} for r in rows]
    for tag, keys in scenarios.items():
        q = np.array([[a[k]["score"] for k in keys] for a in all_rows])
        high = np.array([[a[k]["alert"] for k in keys] for a in all_rows])
        primary = rates(old, q, weights)
        out["conditions"][tag] = dict(
            **primary,
            alerts=int(high.sum()),
            assessed=int(high.size),
            pages_any=int(high.any(axis=1).sum()),
            pages_all=int(high.all(axis=1).sum()),
        )
    return out


def panel(rows, params, d, stage):
    w = weights_for(rows, d, stage)
    result = dict(
        sample=sizes(rows),
        primary=performance(rows, params["full"], SCENARIOS, w),
        overlap=performance(rows, params["overlap"], {"both": BOTH}, w),
        transfer={},
    )
    for m in GENERATORS:
        other = next(n for n in GENERATORS if n != m)
        result["transfer"][m] = performance(rows, params[m], {other: MODELS[other]}, w)
    return result


def historical(all_rows, selected, params):
    if not {r["case"] for r in selected} <= {r["case"] for r in all_rows}:
        raise ValueError("Missing earlier slide")
    out = []
    for r in all_rows:
        item = s.score_page(r, params)
        out.append(
            {
                **{k: r[k] for k in ("case", "group", "author", "page")},
                **{k: item[k] for k in ("probability", "tail", "alert")},
            }
        )
    return dict(
        sample=sizes(all_rows), alerts=warnings(all_rows, [a["alert"] for a in out]), observations=out
    )


def summary(stage):
    labels, excluded = partition()
    saved = load_json(s.FILE)
    if saved["membership"] != labels or saved["version"] != s.VERSION:
        raise ValueError("Layout fit does not correspond to this author split")
    report = dict(parameters=sha256(s.FILE), stage=stage, draws=DRAWS, domains={})
    with threadpool_limits(1):
        if stage == "later":
            d = "slide-aesthetics"
            report["earlier_slides"] = historical(
                earlier_pages.records("all-slides"), earlier_pages.records(d), saved["domains"][d]["full"]
            )
        for d in conference_design.DOMAINS:
            if stage == "later":
                pages = [r for r in table(d, conference) if labels[r["author"]] == "test"]
            else:
                pages = list(table(d, earlier_pages))
                if any(r["author"] not in excluded for r in pages):
                    raise ValueError("Unexpected earlier author")
            result = panel(pages, saved["domains"][d], d, stage)
            report["domains"][d] = result
            print(stage, d, result["sample"], result["primary"]["conditions"]["both"], flush=True)
    save_json(DEST / (stage + ".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["later", "earlier"])
    summary(p.parse_args().stage)
