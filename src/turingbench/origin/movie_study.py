"""Film-block summaries from anonymous measurements. Scores do not require access to the comments."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from . import movie_archive as h
from . import movie_comparisons as rows
from . import movie_words as w
from .catalog import load_json, save_json
from .common import read

DRAWS = 10_000
AXES = ("attitude", "hit", "repeat")
PUBLISHED = h.OUT / "published.json"
CONTROLLED = h.OUT / "controlled.json"


def repeated(z):
    if z["positions"] < 0 or not 0 <= z["shared"] <= z["positions"]:
        raise ValueError("Invalid six-character window counts")
    return z["shared"] / z["positions"] if z["positions"] else None


def mean_values(seq):
    return {k: mean(s[k] for s in seq) for k in seq[0]}


def comparison(views, columns):
    return {k: dict(human=views[0][k], model=views[1][k], change=views[1][k] - views[0][k]) for k in columns}


def summary_2side(tab, columns):
    return comparison([mean_values([x[i] for x in tab]) for i in (0, 1)], columns)


def distribution(table):
    """First average each condition within film and generator. Preserve absent cells."""
    per_movie = defaultdict(list)
    per_engine = defaultdict(list)
    columns = ("first", "hit", "repeat", "title")
    pooled = []
    for (film, m), records in sorted(table.items()):
        data = [mean_values([r[i] for r in records]) for i in (0, 1)]
        per_movie[film].append(data)
        per_engine[m].append(data)
        pooled.extend(records)
    films = [[mean_values([obj[j] for obj in entries]) for j in (0, 1)] for entries in per_movie.values()]
    return dict(
        films=len(films),
        pairs=len(pooled),
        cells=len(table),
        equal_film=summary_2side(films, columns),
        by_system={m: dict(films=len(v), effects=summary_2side(v, columns)) for m, v in per_engine.items()},
        weighted_by_input=summary_2side(pooled, columns),
    )


def published():
    meta = rows.public_meta()
    data = list(read(rows.OPEN))
    if len({(r["case"], r["model"]) for r in data}) != len(data) or len(data) != meta["counts"]["pairs"]:
        raise ValueError("Duplicated or missing source comparison")
    entries = defaultdict(list)
    for x in data:
        if x["model"] not in h.SOURCES or x["prompt"] not in h.TEMPLATES.values() or x["year"] >= 2022:
            raise ValueError("Changed comparison label")
        entries[x["prompt"]].append(x)
    out = {}
    for cond, records in sorted(entries.items()):
        keep = defaultdict(list)
        filtered = defaultdict(list)
        for z in records:
            if z["width"] < h.MIN_HAN:
                continue
            if z["width"] != min(w.WINDOW, z["human"]["han"], z["output"]["han"]):
                raise ValueError("Changed comparison width")
            point = []
            for t in ("human", "output"):
                item = z[t]
                if item["positions"] != z["width"] - 5 or not 0 <= item["hit"] <= 1:
                    raise ValueError("Changed retained windows")
                point.append(
                    dict(first=item["first"], hit=item["hit"], repeat=repeated(item), title=item["title"])
                )
            keep[z["group"], z["model"]].append(point)
            if z["screened"]:
                filtered[z["group"], z["model"]].append(point)
        s = distribution(keep)
        s.update(
            all_rows=len(records),
            cases=len({r["case"] for r in records}),
            titles=Counter(x["group"] for x in records),
            systems=Counter(x["model"] for x in records),
            off_20=sum(r["output"]["off"] for r in records),
            off_by_system={
                m: mean(r["output"]["off"] for r in records if r["model"] == m) for m in h.SOURCES
            },
            screened_subset=distribution(filtered),
        )
        out[cond] = s
    by_case = Counter(r["case"] for r in data)
    archive = load_json(h.META)
    if len(by_case) != archive["selection"]["included"] or len(out) != len(h.TEMPLATES):
        raise ValueError("Missing published candidate or condition")
    result = dict(
        rows=len(data),
        people_keys=len(by_case),
        versions_per_case=Counter(by_case.values()),
        movies=len({r["group"] for r in data}),
        prompts=out,
    )
    save_json(PUBLISHED, result)
    print("movies", result["movies"], "pairs", result["rows"], "personal", out["personal"]["pairs"])


def item(contrasts, model, view):
    a, b = (z["scores"][model][view] for z in contrasts)
    gains = [repeated(q) for q in (a, b)]
    return dict(
        attitude=float(b["attitude"] > a["attitude"]) + 0.5 * (b["attitude"] == a["attitude"]),
        hit=(a["hit"] + b["hit"]) / 2,
        repeat=mean(v for v in gains if v is not None) if any(v is not None for v in gains) else None,
        intact=mean(t["intact"] / max(1, t["positions"]) for t in (a, b)),
        inner=mean(t["inner"] / max(1, t["positions"]) for t in (a, b)),
    )


def bootstrap(values):
    raw = np.asarray(values, dtype=float)
    if (
        not np.isfinite(raw).all()
        or raw.ndim != 3
        or raw.shape[1:] != (len(rows.SIDES), len(AXES))
        or len(raw) < 2
    ):
        raise ValueError("Wrong movie resampling blocks")
    rng = np.random.default_rng(817223)
    weights = rng.multinomial(len(raw), [1 / len(raw)] * len(raw), size=DRAWS) / len(raw)
    contrasts = raw[:, 1:, :].mean(axis=1) - raw[:, 0, :]
    estimates = contrasts.mean(axis=0)
    draws = weights @ contrasts
    alpha = 0.05 / (2 * len(AXES))
    lo, hi = np.quantile(draws, [alpha, 1 - alpha], axis=0)
    return {
        k: dict(
            change=float(estimates[j]),
            interval=[float(lo[j]), float(hi[j])],
            higher=int((contrasts[:, j] > 1e-12).sum()),
            lower=int((contrasts[:, j] < -1e-12).sum()),
        )
        for j, k in enumerate(AXES)
    }


def controlled_effects(records, view):
    groups = defaultdict(list)
    dropped = 0
    for z in records:
        if z["width"] < h.MIN_HAN and view == "common":
            continue
        scores = {m: item(z["reviews"], m, view) for m in rows.SIDES}
        if any(s["repeat"] is None for s in scores.values()):
            if view == "common":
                raise ValueError("No six-character windows in a matched review")
            # A text containing fewer than six characters has no repeated six-character expression.
            for q in scores.values():
                if q["repeat"] is None:
                    dropped += 1
                    q["repeat"] = 0.0
        groups[z["group"]].append(scores)
    by_movie = {g: {m: mean_values([r[m] for r in v]) for m in rows.SIDES} for g, v in sorted(groups.items())}
    effects = bootstrap([[[r[m][j] for j in AXES] for m in rows.SIDES] for r in by_movie.values()])
    return dict(
        groups=len(groups),
        cases=sum(map(len, groups.values())),
        without_grams=dropped,
        per_film=by_movie,
        change=effects,
        equal_film={m: mean_values([r[m] for r in by_movie.values()]) for m in rows.SIDES},
        equal_case={m: mean_values([r[m] for v in groups.values() for r in v]) for m in rows.SIDES},
    )


def controlled():
    rows.controlled_meta()
    matches = list(read(rows.CONTROLLED))
    schedule = list(read(h.SCHEDULE))
    if len(matches) != len(schedule) or len(matches) != load_json(h.META)["matched"]:
        raise ValueError("Changed paired movie count")
    totals = defaultdict(Counter)
    for p, r in zip(schedule, matches, strict=True):
        if any(p[k] != r[k] for k in p):
            raise ValueError("Changed ordered pair")
        lo, hi = r["reviews"]
        if not (
            lo["stars"] in (1, 2)
            and hi["stars"] in (4, 5)
            and lo["case"] == p["low"]
            and hi["case"] == p["high"]
        ):
            raise ValueError("Reversed review")
        if r["width"] != min(w.WINDOW, *(q["han"] for side in (lo, hi) for q in side["scores"].values())):
            raise ValueError("Unmatched comparison widths")
        for side in (lo, hi):
            if set(side["scores"]) != set(rows.SIDES) or side["year"] >= 2022:
                raise ValueError("Incomplete or undated contrast")
            for m, x in side["scores"].items():
                for k in (
                    "title",
                    "first",
                    "rating",
                    "off",
                    "characters",
                    "han",
                    "nonempty",
                    "clipped",
                    "tokens",
                ):
                    if k in x:
                        totals[m][k] += int(x[k])
                totals[m]["total"] += 1
                for view, width in (("common", r["width"]), ("all", min(x["han"], w.WINDOW))):
                    if view == "common" and width < h.MIN_HAN:
                        if view in x:
                            raise ValueError("Retained a short review")
                        continue
                    f = x[view]
                    if (
                        f["positions"] != max(0, width - 5)
                        or f["retained"] != width
                        or not 0 <= f["hit"] <= 1
                    ):
                        raise ValueError("Different six-character window budget")
    result = dict(
        total=len(matches),
        surface=totals,
        draws=DRAWS,
        axes=AXES,
        adjusted=1 - 0.05 / len(AXES),
        common=controlled_effects(matches, "common"),
        all=controlled_effects(matches, "all"),
    )
    save_json(CONTROLLED, result)
    print("pairs", result["total"], "matched", result["common"]["cases"], result["common"]["change"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("published", "controlled"))
    (published if p.parse_args().phase == "published" else controlled)()
