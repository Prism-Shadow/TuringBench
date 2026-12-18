"""A localization check on historical short-story continuations, without fitting a boundary model."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from statistics import fmean

import numpy as np
from threadpoolctl import threadpool_limits

from . import boundary as b
from . import metrics, passage_inputs, passage_train, public_review, writing
from . import passages as p
from .catalog import save_json, sha256
from .common import uid

TAG = "boundary-stories"
DOMAIN = "fiction"
OUT = b.OUT / "stories.json"
DRAWS = 2000


def prepare():
    data, _, sources, _ = b.raw()
    if data != list(b.checked()):
        raise ValueError("Mismatched RoFT sample")
    idx = passage_inputs.Index()
    idx.note_training(DOMAIN)
    materials = []
    for r in data:
        if r["genre"] != "Short Stories":
            continue
        c = r["case"]
        sentences = [writing.clean(s) for s in sources[c]]
        text = writing.clean(" ".join(sentences))
        tokens = [p.units(s) for s in sentences]
        all_tokens = p.units(text)
        if [u[2] for u in all_tokens] != [u[2] for t in tokens for u in t]:
            raise ValueError("Units span two different sentences")
        one = {str(i): idx.record(DOMAIN, v, tokens[i]) for i, v in enumerate(sentences)}
        views = dict(native=dict(whole=idx.record(DOMAIN, text, all_tokens)), sentence=one)
        materials.append(dict(case=c, group=r["group"], views=views))
    idx.save(
        TAG,
        materials,
        dict(source=sha256(b.INDEX), training=sha256(passage_train.PUBLIC / "fiction.jsonl.gz")),
    )


def fractions(n, first):
    if not 0 <= first <= n:
        raise ValueError("Invalid change point")
    return [max(0, j - max(i, first)) / (j - i) for i, j in p.ranges(n)]


def order(values, ratios):
    if len(values) != len(ratios):
        raise ValueError("Windows do not match")
    comparisons = []
    for i, j in combinations(range(len(ratios)), 2):
        if ratios[i] != ratios[j]:
            v = (ratios[j] - ratios[i]) * (values[j] - values[i])
            comparisons.append(1.0 if v > 0 else (0.5 if v == 0 else 0.0))
    return fmean(comparisons) if comparisons else None


def jumps(values):
    if len(values) != 10 or not np.isfinite(values).all():
        raise ValueError("Expected ten sentence scores")
    diff = np.diff(values)
    best = np.isclose(diff, diff.max(), rtol=0, atol=1e-12)
    return diff, best.astype(float) / best.sum()


def matched_null(entries, draws=DRAWS):
    """Re-estimate the location distribution within each generator on every shared prompt resample."""
    if not entries:
        raise ValueError("No complete mixed examples")
    ids, g = np.unique([r["group"] for r in entries], return_inverse=True)
    models, k = np.unique([r["model"] for r in entries], return_inverse=True)
    totals = np.zeros((len(ids), len(models), 19))
    for i, r in enumerate(entries):
        y = r["last"]
        v = totals[g[i], k[i]]
        v[y] += 1
        v[9:18] += r["weights"]
        v[18] += r["weights"][y]

    def summarize(w):
        u = (w @ totals.reshape(len(ids), -1)).reshape(len(w), len(models), 19)
        observed = u[:, :, 18].sum(axis=1)
        size = u[:, :, :9].sum(axis=2)
        chance = (u[:, :, :9] * u[:, :, 9:18]).sum(axis=2)
        expected = (chance / np.maximum(size, 1)).sum(axis=1)
        n = size.sum(axis=1)
        return np.column_stack((observed, expected, observed - expected)) / n[:, None]

    point = summarize(np.ones((1, len(ids))))[0]
    intervals = np.concatenate([summarize(w) for w in metrics.weights(len(ids), draws, uid(ids.tolist()))])
    return dict(
        n=len(entries),
        groups=len(ids),
        **{
            name: dict(estimate=float(v), interval=metrics.interval(d))
            for name, v, d in zip(("hit", "matched", "difference"), point, intervals.T, strict=True)
        },
    )


def facts(rec, source):
    if (
        rec["group"] != source["group"]
        or rec["case"] != source["case"]
        or set(source["views"]) != {"native", "sentence"}
        or set(source["views"]["native"]) != {"whole"}
        or set(source["views"]["sentence"]) != {str(j) for j in range(10)}
    ):
        raise ValueError("Different story displays")
    whole = source["views"]["native"]["whole"]
    s = [source["views"]["sentence"][str(i)] for i in range(10)]
    if whole["units"] != sum(t["units"] for t in s):
        raise ValueError("Sentence alignment failure")
    for part in [whole, *s]:
        if (
            part["domain"] != DOMAIN
            or [v[0] for v in part["parts"]] != [z - a for a, z in p.ranges(part["units"])]
            or not 0 <= part["seen"] <= len(part["parts"])
        ):
            raise ValueError("Unexpected passage scores")
    h = rec["last"]
    n = whole["units"]
    offset = sum(t["units"] for t in s[: h + 1])
    report = p.vote(whole["parts"], p.configuration(DOMAIN)[0], script=whole["script"])
    v = dict(
        probability=report["probability"],
        fraction=(n - offset) / n if n else 0,
        human=int(report["decision"] == "human"),
        uncertain=int(report["decision"] == "uncertain"),
        model=int(report["decision"] == "model"),
        seen_whole=int(bool(whole["seen"])),
        seen_sentence=int(any(t["seen"] for t in s)),
        windows=len(whole["parts"]),
    )
    scores = [max(-p.CLIP, min(p.CLIP, z)) for _, z in whole["parts"]]
    if h < 9:
        match = order(scores, fractions(n, offset))
        if match is not None:
            v["more_generated_higher"] = match
    if any(not entry["units"] for entry in s):
        return v, None
    diff, q = jumps([p.score(t["parts"])[0] for t in s])
    v["max_jump"] = float(diff.max())
    if h == 9:
        return v, None
    v.update(
        first_higher=int(diff[h] > 1e-12) + 0.5 * int(abs(diff[h]) <= 1e-12),
        equal=int(abs(diff[h]) <= 1e-12),
        adjacent_change=float(diff[h]),
        immediately_repeats=rec["repeat"][h],
        largest_hit=float(q[h]),
    )
    return v, dict(group=rec["group"], model=rec["model"], last=h, weights=q)


def summary():
    scores = {v["case"]: v for v in passage_inputs.recorded(TAG)}
    data = [r for r in b.checked() if r["genre"] == "Short Stories"]
    events = []
    localized = []
    for r in data:
        row, point = facts(r, scores.pop(r["case"]))
        events.append((r, row))
        if point is not None:
            localized.append(point)
    if scores:
        raise ValueError("Unknown stories")
    counts = Counter(r["model"] for r in data)
    groups = {}
    for source in ("mixed", *sorted(counts)):
        subset = [
            (r, v)
            for r, v in events
            if (r["model"] != "human" if source == "mixed" else r["model"] == source)
        ]
        groups[source] = public_review.summary([r["group"] for r, _ in subset], [v for _, v in subset], DRAWS)
        groups[source]["decisions"] = {
            k: sum(v[k] for _, v in subset) for k in ("human", "uncertain", "model")
        }
    comparison = matched_null(localized)
    if abs(comparison["hit"]["estimate"] - groups["mixed"]["means"]["largest_hit"]) > 1e-12:
        raise ValueError("Different sentence denominators")
    save_json(
        OUT,
        dict(
            source=sha256(b.INDEX),
            scores=sha256(passage_inputs.CACHE / f"{TAG}.json"),
            n=len(data),
            counts=dict(counts),
            draws=DRAWS,
            by_source=groups,
            matched_null=comparison,
        ),
    )
    print("Story localization", len(data), comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "infer", "summary"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.stage == "prepare":
            prepare()
        elif args.stage == "infer":
            passage_inputs.infer([TAG], args.device, args.batch)
        else:
            summary()
