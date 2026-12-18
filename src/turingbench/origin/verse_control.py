"""Author-held-out controls: randomized target identities, and filtering any repeated 7-character line."""

from __future__ import annotations

from collections import Counter
from math import fsum
from statistics import mean

from . import verse_fit as fit
from . import verse_study as study
from .catalog import load_json, save_json
from .challenge_files import MODELS
from .common import rng
from .metrics import roc

N = 10


def eligible(rows):
    return [r for r in rows if all(study.poem(r, k)["strict"] for k in MODELS)]


def shuffle(rows, seed):
    """Independently permute the assignments on each prompt, preserving the four actual texts."""
    for row in rows:
        choices = [study.poem(row, k) for k in study.FIXED]
        rng("verse", "permutation", seed, row["case"]).shuffle(choices)
        yield dict(
            case=row["case"],
            group=row["group"],
            split=row["split"],
            lines=[row["lines"][0], *choices[0]["lines"]],
            models={m: {"plain": x} for m, x in zip(MODELS, choices[1:], strict=True)},
        )


def one(rows, seed, lookup):
    shuffled = list(shuffle(rows, seed))
    recipe = fit.train(shuffled, MODELS, lookup)
    test = fit.complete(shuffled, "test", MODELS)
    pred = [
        [fit.f.predict(recipe, line, lookup) for line in versions] for versions in fit.books(test, MODELS)
    ]
    y = [0] * len(test) + [1] * len(test)
    stats = {}
    for metric in ("raw", "probability"):
        h = [d[0][metric] for d in pred]
        values = [roc(y, h + [z[j][metric] for z in pred]) for j in range(1, len(MODELS) + 1)]
        stats[metric] = dict(auc=values, average=mean(values))
    return dict(seed=seed, C=recipe["C"], usable=recipe["tails"]["usable"], **stats)


def retained(rows):
    used = {
        line for r in rows if r["split"] == "train" for k in study.FIXED for line in study.poem(r, k)["lines"]
    }
    flagged = Counter()
    keep = []
    for r in rows:
        if r["split"] != "test":
            continue
        overlap = [k for k in study.FIXED if used.intersection(study.poem(r, k)["lines"])]
        if overlap:
            flagged.update(overlap)
        else:
            keep.append(r)
    return keep, dict(training_lines=len(used), flagged={k: flagged[k] for k in study.FIXED})


def components(raw):
    """Partial, uncalibrated scores for ranking. Keep the trained coefficients fixed."""
    terms = raw["terms"]
    if len(terms) != 22 or fit.f.LABELS[15] != "按本题要求押韵":
        raise ValueError("Changed verse feature definitions")
    return dict(
        full=raw["raw"],
        lexical=fsum(terms[:9]),
        repetition=fsum(terms[9:15]),
        rhyme=fsum(terms[15:]),
        without_lexical=fsum(terms[9:]),
    )


def diagnostics(rows, recipe, lookup):
    pairs = [
        [fit.f.predict(recipe, line, lookup) for line in versions] for versions in fit.books(rows, MODELS)
    ]
    result = {}
    for j, model in enumerate(MODELS, start=1):
        tables = {}
        for key in ("all", "both_pass"):
            kept = [
                (r["group"], components(p[0]), components(p[j]))
                for r, p in zip(rows, pairs, strict=True)
                if key == "all" or (p[0]["x"][15] and p[j]["x"][15])
            ]
            auc = {}
            y = [0] * len(kept) + [1] * len(kept)
            for part in kept[0][1] if kept else []:
                auc[part] = roc(y, [a[part] for _, a, _ in kept] + [b[part] for _, _, b in kept])
            tables[key] = dict(n=len(kept), groups=len({r[0] for r in kept}), auc=auc)
        result[model] = tables
    return result


def main():
    from threadpoolctl import threadpool_limits

    rows, lookup, _ = study.source()
    study.answers(rows)
    scores = load_json(study.OUT / "test.json")
    base = eligible(rows)
    test = fit.complete(base, "test", MODELS)
    if fit.describe(test) != scores["test"]:
        raise ValueError("Unexpected test selection")
    keep, stat = retained(base)
    with threadpool_limits(1):
        frozen = load_json(study.OUT / "reader.json")["deploy"]
        groups = sorted({r["group"] for r in test})
        boot = dict(
            zip(groups, fit.rand("verse", "test").exponential(size=(len(groups), fit.DRAWS)), strict=True)
        )
        recheck, estimates = fit.score(keep, MODELS, frozen, lookup, boot)
        if any(t != scores["predictions"][k][m] for k, v in recheck.items() for m, t in v.items()):
            raise ValueError("Frozen score changed during line filtration")
        permuted = []
        for i in range(N):
            permuted.append(one(base, i, lookup))
            print(i, permuted[-1]["probability"]["average"], flush=True)
    result = dict(
        test=fit.describe(test),
        no_overlap=fit.describe(keep),
        overlap=stat,
        estimates=estimates,
        exploratory=diagnostics(keep, frozen, lookup),
        permutations=permuted,
    )
    for k in ("raw", "probability"):
        v = [r[k]["average"] for r in permuted]
        result[k] = dict(mean=mean(v), lowest=min(v), highest=max(v))
    save_json(study.OUT / "controls.json", result)
    print("negative control", result["probability"], "retained", len(keep))


if __name__ == "__main__":
    main()
