"""What if we withheld readings that are far from both training populations?"""

from __future__ import annotations

import argparse

import numpy as np

from . import peer_review as pr
from . import transfer_review as transfer
from . import typical_fit as fit
from . import typicality as t
from .catalog import save_json, sha256
from .common import SEED, read, write

PROBES = t.OUT / "diagnostics.jsonl.gz"
SUMMARY = t.OUT / "transfer.json"
N = 2000


def versions(name):
    return ("human", *(("ai",) if name.startswith("held-") else ()), *pr.MODELS)


def package(name):
    d = transfer.SETTINGS[name]
    keys = versions(name)
    ref = t.reference("main", d)
    records = []
    obs = []
    for r in transfer.rows(name):
        if r["split"] != ("test" if name.startswith("held-") else "external"):
            continue
        scores = r["scores"]["native"]
        x = r["views"]["native"]
        if scores.keys() != x.keys() or "human" not in x or not set(x) <= set(keys):
            raise ValueError("Missing historical observation")
        if set(x) != set(keys):
            yield dict(panel=name, case=r["case"], group=r["group"], missing=sorted(set(keys) - set(x)))
            continue
        obs.append([x[k] for k in keys])
        records.append((r["case"], r["group"], scores))
    ranks = fit.ranks(np.array(obs, dtype=float), ref)
    for (case, group, scores), values in zip(records, ranks, strict=True):
        by_source = {}
        for k, (a, b) in zip(keys, values, strict=True):
            p, _, answer = scores[k]["review"]
            by_source[k] = dict(probability=p, decision=answer, human_rank=float(a), model_rank=float(b))
        yield dict(panel=name, case=case, group=group, sources=by_source)
    print(name, len(records), flush=True)


def collect():
    write(PROBES, (r for name in transfer.SETTINGS for r in package(name)))


def validate(rows):
    from .catalog import load_json

    meta = load_json(pr.OUT)["cohorts"]
    if set(r["panel"] for r in rows) != set(transfer.SETTINGS):
        raise ValueError("Wrong transfer panels")
    groups = {name: [] for name in transfer.SETTINGS}
    seen = set()
    for r in rows:
        name = r["panel"]
        d = transfer.SETTINGS[name]
        k = (name, r["case"])
        if k in seen or not r["group"]:
            raise ValueError("Repeated observation")
        seen.add(k)
        if "missing" in r:
            if not r["missing"] or "human" in r["missing"] or not set(r["missing"]) < set(versions(name)):
                raise ValueError("Invalid omission")
            continue
        if set(r["sources"]) != set(versions(name)):
            raise ValueError("Mismatched observations")
        n = t.reference("main", d)["cal_groups"]
        for v in r["sources"].values():
            if not (0 <= v["probability"] <= 1 and v["decision"] in ("model", "human", "uncertain")):
                raise ValueError("Invalid tested direction or score")
            for key in ("human_rank", "model_rank"):
                rank = (n + 1) * v[key]
                if not (1 - 1e-7 <= rank <= n + 1 and abs(rank - round(rank)) < 1e-7):
                    raise ValueError("Invalid calibration rank")
        groups[name].append(r)
    for name, items in groups.items():
        expected = meta[name]
        if len(items) != expected["complete"] or len({r["group"] for r in items}) != expected["groups"]:
            raise ValueError("Cohort differs from original transfer")
    return groups


def summarize(a, base):
    r = pr.numbers(a[0])
    new = pr.numbers(base[0])
    delta = base - a
    return dict(
        actual=r,
        simulated=new,
        change=pr.numbers(delta[0]),
        interval={
            k: np.quantile(d, [0.025, 0.975]).tolist() if np.isfinite(d).all() else None
            for k, d in zip(pr.STATS, delta[1:].T, strict=True)
        },
    )


def evaluate(name, rows, map_index, weights):
    d = transfer.SETTINGS[name]
    n = t.reference("main", d)["cal_groups"]
    if (n + 1) * t.CUTOFF < 1:
        raise ValueError("Inadequate reference for text diagnostic")
    keys = versions(name)
    g, inv = np.unique([r["group"] for r in rows], return_inverse=True)
    events = np.zeros((len(g), len(keys), 6), dtype=int)
    events[:, :, 0] = np.bincount(inv)[:, None]
    for i, k in enumerate(keys):
        values = []
        for r in rows:
            x = r["sources"][k]
            state = t.status(n, x["human_rank"], x["model_rank"])
            values.append(pr.events(x["decision"], state != "far"))
        np.add.at(events[:, i, 1:], inv, np.asarray(values))
    group_weights = weights[:, [map_index[q] for q in g]]
    totals = (group_weights @ events.reshape(len(g), -1)).reshape(len(weights), len(keys), 6)
    measures = {k: pr.metrics(totals[:, [0, j]]) for j, k in enumerate(keys[1:], 1)}
    detail = dict(
        domain=d,
        calibration_groups=n,
        groups=len(g),
        pairs=len(rows),
        counts={k: pr.outputs(events[:, i].sum(axis=0)) for i, k in enumerate(keys)},
        estimates={k: summarize(*v) for k, v in measures.items()},
    )
    return detail, measures


def summary():
    cells = validate(list(read(PROBES)))
    groups = sorted({r["group"] for rows in cells.values() for r in rows})
    indices = {k: i for i, k in enumerate(groups)}
    weights = np.random.default_rng(SEED + 503).exponential(size=(N + 1, len(groups)))
    weights[0] = 1
    reports = {}
    matrix = []
    for name, items in cells.items():
        report, values = evaluate(name, items, indices, weights)
        reports[name] = report
        if name.startswith("held-"):
            matrix.append(values)
        else:
            print(name, report["pairs"], report["counts"]["human"], report["counts"]["qwen9"], flush=True)
    overall = {}
    if len(matrix) != 12:
        raise ValueError("Expected all text domains")
    for k in versions("held-")[1:]:
        combined = np.mean(np.stack([m[k] for m in matrix]), axis=0)
        overall[k] = summarize(*combined)
        print(k, overall[k]["change"], flush=True)
    save_json(SUMMARY, dict(measurements=sha256(PROBES), draws=N, summaries=reports, macro=overall))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect", "summary"])
    with threadpool_limits(1):
        {"collect": collect, "summary": summary}[p.parse_args().stage]()
