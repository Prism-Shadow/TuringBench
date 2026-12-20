"""Equal-provider, equal-question analyses of comparable excerpts; never count configurations as authors."""

from __future__ import annotations

from collections import Counter
from statistics import NormalDist

import numpy as np

from . import genres as g
from .catalog import save_json, sha256
from .genres_cache import GENRES

FAMILY = 5 * len(GENRES)
SUMMARY = g.OUT / "comparisons.json"
TITLES = ("repeat4", "unique", "singletons", "sample_minus_greedy", "penalty_minus_none")
CONF = NormalDist().inv_cdf(1 - 0.05 / (2 * FAMILY))
CHAT = ("llama-chat", "mistral-chat", "mpt-chat", "chatgpt", "cohere-chat", "gpt4")
CAP = 0.1


def estimate(groups, x, infer=False):
    """Cluster influence of the unweighted question mean. A stratum with few groups is only descriptive."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) != len(groups) or not np.isfinite(x).all():
        raise ValueError("Unpaired sample")
    if not len(x):
        return dict(n=0, groups=0, mean=None, se=None, simultaneous=None)
    unique, ids = np.unique(groups, return_inverse=True)
    n = len(x)
    m = len(unique)
    point = float(np.mean(x))
    out = dict(n=n, groups=m, mean=point, se=None, simultaneous=None)
    if infer and m >= 30:
        sums = np.bincount(ids, weights=x - point)
        se = float(np.sqrt(m / (m - 1) * (sums @ sums)) / n)
        out.update(se=se, simultaneous=[point - CONF * se, point + CONF * se])
    return out


def weights(model):
    where = [j for j, row in enumerate(g.CONFIGS) if row[0] == model]
    if len(where) != (4 if model in g.REFERENCE else 2):
        raise ValueError("Configuration omitted")
    return where


def complete_effects(human, versions):
    """Array dimensions are prompt, configuration, measure. Intervention effects concern four-gram repetition."""
    if (
        versions.shape != (len(human), len(g.CONFIGS), len(g.STATS))
        or human.shape != (len(versions), len(g.STATS))
        or not np.isfinite(versions).all()
        or not np.isfinite(human).all()
    ):
        raise ValueError("Expected the complete paired panel")
    systems = np.stack([versions[:, weights(model)].mean(axis=1) for model in g.SYSTEMS], axis=1)
    matched = systems.mean(axis=1)
    treatments = []
    for name in g.REFERENCE:
        a, b, c, d = [
            versions[:, g.CONFIGS.index((name, mode, penalty)), 0]
            for mode in ("greedy", "sampling")
            for penalty in ("no", "yes")
        ]
        treatments.append(
            np.stack([0.5 * ((c - a) + (d - b)), 0.5 * ((b - a) + (d - c)), (d - c) - (b - a)], axis=1)
        )
    interventions = np.stack(treatments, axis=1)
    avg = interventions.mean(axis=1)
    return dict(
        human=human,
        macro=matched,
        systems=systems,
        interventions=interventions,
        contrasts=np.column_stack([matched - human, avg[:, :2]]),
        interaction=avg[:, 2],
    )


def averages(d):
    return [float(x) for x in np.mean(d, axis=0)] if len(d) else None


def diagnostic(groups, human, model):
    """Exploratory, pointwise normal intervals. Cap BEFORE averaging systems within a question."""

    def compare(x):
        out = estimate(groups, x, True)
        out.pop("simultaneous")
        se = out["se"]
        out["pointwise"] = None if se is None else [out["mean"] + j * se for j in (-1.96, 1.96)]
        out["higher"] = int((x > 1e-12).sum())
        out["lower"] = int((x < -1e-12).sum())
        out["same"] = int(len(x) - out["higher"] - out["lower"])
        return out

    if model.ndim != 2 or human.shape != (len(model),) or not model.shape[1]:
        raise ValueError("Misaligned panel")
    return dict(
        human=float(human.mean()) if len(human) else None,
        model=float(model.mean()) if len(model) else None,
        nonzero_human=int((human > 0).sum()),
        nonzero_model=int((model > 0).sum()),
        versions=int(model.size),
        difference=compare(model.mean(axis=1) - human),
        capped=compare(np.minimum(model, CAP).mean(axis=1) - np.minimum(human, CAP)),
    )


def probe(groups, h, v, systems, paired_modes, *, match=None):
    """Recompute the sample for each family. The two modes in the matched panel share each prompt."""
    modes = ("sampling", "greedy") if paired_modes else ("sampling",)
    pairs = {mode: [g.CONFIGS.index((key, mode, "no")) for key in systems] for mode in modes}
    keep = np.isfinite(v[:, sum(pairs.values(), []), 0]).all(axis=1)
    if match is not None:
        if not np.all(keep[match]):
            raise ValueError("Requested sample has unreadable configurations")
        keep = match
    out = dict(n=int(keep.sum()), groups=len(np.unique(groups[keep])))
    for mode, idx in pairs.items():
        model = v[keep][:, idx, 0]
        human = h[keep, 0]
        shared = groups[keep]
        out[mode] = dict(
            average=diagnostic(shared, human, model),
            systems={key: diagnostic(shared, human, model[:, j : j + 1]) for j, key in enumerate(systems)},
        )
    return out


def assess(genre):
    keys = list(g.STATS)
    j = [g.COLS.index(k) for k in keys]
    human, generated, groups = [], [], []
    primary = Counter()
    for row in g.checked(genre):
        groups.append(row["group"])
        human.append([row["human"][i] for i in j])
        generated.append([[t[i] for i in j] if t else [np.nan] * len(j) for t in row["ai"]])
        primary[row["split"]] += int(row["primary"] is not None)
    groups = np.asarray(groups)
    h = np.asarray(human, dtype=float)
    v = np.asarray(generated, dtype=float)
    if np.any((v > 1) | (v < 0)) or np.any((h > 1) | (h < 0)):
        raise ValueError("Expected fractions")
    keep = np.isfinite(v).all(axis=(1, 2))
    clean = complete_effects(h[keep], v[keep])
    paired = {}
    for key, vector in zip(TITLES, clean["contrasts"].T, strict=True):
        paired[key] = estimate(groups[keep], vector, True)
    systems = {}
    for i, name in enumerate(g.SYSTEMS):
        full = np.isfinite(v[:, weights(name)]).all(axis=(1, 2))
        comparison = v[full][:, weights(name)].mean(axis=1)
        out = dict(
            common=averages(clean["systems"][:, i]),
            within_system=dict(
                n=int(full.sum()),
                groups=len(np.unique(groups[full])),
                human=averages(h[full]),
                model=averages(comparison),
            ),
        )
        if name in g.REFERENCE:
            out["sampling_penalty_interaction"] = averages(clean["interventions"][:, i])
        systems[name] = out
    configs = []
    for k, c in enumerate(g.CONFIGS):
        valid = np.isfinite(v[:, k]).all(axis=1)
        configs.append(
            dict(
                system=c[0],
                method=c[1],
                penalty=c[2],
                n=int(valid.sum()),
                groups=len(np.unique(groups[valid])),
                human=averages(h[valid]),
                model=averages(v[valid, k]),
                common=averages(v[keep, k]),
            )
        )
    return dict(
        dataset=sha256(g.index(genre)),
        n=len(h),
        groups=len(np.unique(groups)),
        models_per_question=float(np.isfinite(v[:, :, 0]).sum() / len(h)),
        primary=primary,
        complete=dict(
            n=int(keep.sum()),
            groups=len(np.unique(groups[keep])),
            contrasts=paired,
            human=averages(clean["human"]),
            model=averages(clean["macro"]),
            interaction=estimate(groups[keep], clean["interaction"]),
        ),
        systems=systems,
        settings=configs,
        excluded_human=averages(h[~keep]),
        fixed={
            "complete_all": probe(groups, h, v, g.SYSTEMS, True, match=keep),
            "complete_chat": probe(groups, h, v, CHAT, True, match=keep),
            "all_sampling_chat": probe(
                groups,
                h,
                v,
                CHAT,
                False,
                match=np.isfinite(
                    v[:, [g.CONFIGS.index((key, "sampling", "no")) for key in g.SYSTEMS], 0]
                ).all(axis=1),
            ),
        },
        posthoc={
            family: {
                "sampling_only": probe(groups, h, v, names, False),
                "both": probe(groups, h, v, names, True),
            }
            for family, names in (("all", g.SYSTEMS), ("chat", CHAT))
        },
    )


def summary():
    studies = {d: assess(d) for d in GENRES}
    result = dict(
        comparisons=FAMILY,
        critical=CONF,
        window=g.N,
        features=g.STATS,
        genres=studies,
        sensitivity_cap=CAP,
        sensitivity_systems=CHAT,
    )
    for d, s in studies.items():
        print(
            d,
            s["n"],
            s["complete"]["n"],
            s["complete"]["groups"],
            s["complete"]["contrasts"]["repeat4"],
            flush=True,
        )
    save_json(SUMMARY, result)


if __name__ == "__main__":
    summary()
