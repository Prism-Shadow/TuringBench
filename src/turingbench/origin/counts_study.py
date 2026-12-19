"""Audit a count-conditioned reader under fixed thresholds. No test label is used for calibration."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import counts as c
from . import counts_infer as run
from . import counts_reader as reader
from . import counts_sensitivity as sensitivity
from . import genres
from .catalog import CORE, EXTRA, save_json, sha256
from .metrics import calibrate, calibration_bins, interval, rand, roc

DRAWS = 1200
FIELDS = (
    "auc",
    "brier",
    "coverage",
    "fpr",
    "tpr",
    "reverse",
    "correct_human",
    "model_confirmed",
    "human_confirmed",
)
STRATA = {"core": tuple(CORE), "extensions": tuple(sorted(EXTRA)), "genres": tuple(genres.LABELS)}


def fit(rows):
    """Use every development pair only for the gate. Neither labels nor ranks from holdouts enter this fit."""
    if set(rows) != {"dev", "cal"}:
        raise ValueError("Calibration requires the two dedicated splits")
    d = rows["dev"]
    a = rows["cal"]
    if (
        not d
        or not a
        or {r[0] for r in d} & {r[0] for r in a}
        or any(len(block) % 2 or any(x[1] != i % 2 for i, x in enumerate(block)) for block in (d, a))
    ):
        raise ValueError("Unpaired or overlapping calibration inputs")
    res = {}
    for engine in reader.ENGINES:
        models = [r[2][engine] for r in a]
        y = [r[1] for r in a]
        scores = calibrate(y, models)
        scores.update(
            n=len(a) // 2,
            groups=len({r[0] for r in a}),
            dev_pairs=len(d) // 2,
            dev_auc=roc([r[1] for r in d], [r[2][engine] for r in d]),
            human=sorted(models[::2]),
            model=sorted(models[1::2]),
        )
        scores["gates"] = reader.gates(scores)
        res[engine] = scores
    res["chinese"]["omissions"] = sensitivity.exclusions(a)
    return res


def inspect_rows(d):
    calibration = defaultdict(list)
    test = defaultdict(dict)
    for p, cells, group, lang in run.checked(d):
        row = p["case"]
        tag = p["tag"]
        split = p["split"]
        scores = p["output"]
        z = scores["full"]
        if split in ("dev", "cal"):
            if set(scores) != {"full"}:
                raise ValueError("Unexpected ablation")
            calibration[split].append(
                (group, run.DIRECT.index(tag), dict(chinese=z["margin"], simple=c.simple(cells)))
            )
        else:
            obs = reader.observed(cells, scores)
            if tag in test[row] or split not in run.HOLDOUT:
                raise ValueError("Ambiguous holdout")
            test[row][tag] = dict(
                group=group, lang=lang, split=split, teacher=z, greedy=p["free"], observations=obs
            )
    params = fit(calibration)
    cg = {r[0] for block in calibration.values() for r in block}
    for lookup in test.values():
        first = lookup["H"]
        if "M" not in lookup or first["group"] in cg:
            raise ValueError("Invalid test pairing")
        for label, q in lookup.items():
            if any(q[k] != first[k] for k in ("split", "group", "lang")):
                raise ValueError("Holdout changed across versions")
            results = {}
            for name, obs in q.pop("observations").items():
                if name == "chinese" and q["split"] == "test" and label in run.DIRECT:
                    q["primary_obs"] = obs
                decision = reader.decide(obs, params[name])
                results[name] = (decision["p"], decision["direction"], decision["checked"])
            q.update(results)
    return params, test


def interval_map(values):
    return {k: interval(series) for k, series in zip(FIELDS, values.T, strict=True)}


def estimate(p, rows, weights):
    """Weighted Mann-Whitney with tie correction, paired item weights and bounded working memory."""
    h, m = p.T
    order = np.argsort(h, kind="stable")
    low = np.searchsorted(h[order], m, side="left")
    high = np.searchsorted(h[order], m, side="right")
    total = []
    for block in weights:
        w = block / block.sum(axis=1, keepdims=True)
        roll = np.column_stack((np.zeros(len(w)), np.cumsum(w[:, order], axis=1)))
        auc = ((roll[:, low] + roll[:, high]) * w).sum(axis=1) / 2
        total.append(np.column_stack((auc, w @ rows)))
    return np.concatenate(total, axis=0)


def audit(items, free=False):
    rows = [r["teacher"] for r in items]
    z = dict(
        n=len(rows),
        tokens=sum(q["tokens"] for q in rows),
        corrections=sum(q["corrections"] for q in rows),
        intact=sum(q["corrections"] == 0 for q in rows),
        parseable=sum(q["choice"] is not None for q in rows),
    )
    z.update(exact=z["intact"] / z["n"], token_accuracy=1 - z["corrections"] / z["tokens"])
    if free:
        checks = [(r["teacher"], r["greedy"]) for r in items if r["greedy"] is not None]
        z["greedy"] = dict(
            n=len(checks),
            exact=sum(r["exact"] for _, r in checks),
            text_exact=sum(r["text_exact"] for _, r in checks),
            strict=sum(r["strict"] for _, r in checks),
            parseable=sum(r["choice"] is not None for _, r in checks),
            stopped=sum(r["stopped"] for _, r in checks),
            teacher_exact=sum(q["corrections"] == 0 for q, _ in checks),
            exact_disagreement=sum((q["corrections"] == 0) != r["exact"] for q, r in checks),
            comparable=sum(q["choice"] is not None and r["choice"] is not None for q, r in checks),
            choice_changed=sum(
                q["choice"] is not None and r["choice"] is not None and q["choice"] != r["choice"]
                for q, r in checks
            ),
            changed_on_exact=sum(
                q["corrections"] == 0
                and r["strict"]
                and q["choice"] is not None
                and r["choice"] != q["choice"]
                for q, r in checks
            ),
        )
        from . import counts_errors

        z["greedy"].update(counts_errors.totals(r["lines"] for _, r in checks))
    return z


def evaluate(pairs, engine, uncertainty=None):
    if not pairs:
        raise ValueError("Empty evaluation")
    items = [x for pair in pairs for x in pair]
    vectors = [r[engine] for r in items]
    p = np.array([v[0] for v in vectors]).reshape(-1, 2)
    issued = np.array([v[1] for v in vectors]).reshape(-1, 2)
    reviewed = {k: np.array([v[2].get(k, False) for v in vectors]).reshape(-1, 2) for k in c.DIRECTIONS}
    keys = [a["group"] for a, b in pairs]
    stats = np.column_stack(
        [
            (p[:, 0] ** 2 + (1 - p[:, 1]) ** 2) * 0.5,
            (issued != reader.ABSTAIN).mean(axis=1),
            issued[:, 0] == "model",
            issued[:, 1] == "model",
            issued[:, 1] == "human",
            issued[:, 0] == "human",
            reviewed["model"].mean(axis=1),
            reviewed["human"].mean(axis=1),
        ]
    )
    point = estimate(p, stats, [np.ones((1, len(pairs)))])[0]
    truth = np.arange(len(items)) % 2
    if abs(point[0] - roc(truth, p.ravel())) > 1e-8:
        raise ValueError("ROC implementation mismatch")
    result = dict(zip(FIELDS, point.tolist(), strict=True))
    result["counts"] = {
        side: dict(Counter(issued[:, i].tolist())) for i, side in enumerate(("human", "model"))
    }
    result["confirmations"] = {
        k: dict(
            present=sum(k in v[2] for v in vectors),
            verified=int(reviewed[k].sum()),
            among_present=float(reviewed[k].sum() / n) if (n := sum(k in v[2] for v in vectors)) else None,
        )
        for k in c.DIRECTIONS
    }
    result["calibration"] = calibration_bins(truth, p.ravel())
    result["ece"] = sum(r["n"] * abs(r["pred"] - r["rate"]) for r in result["calibration"]) / len(items)
    result["mean_score"] = p.mean(axis=0).tolist()
    result["paired_win"] = float(np.mean((p[:, 1] > p[:, 0]).astype(float) + 0.5 * (p[:, 1] == p[:, 0])))
    result["any_alert_groups"] = len(set(q for q, j in zip(keys, issued[:, 0], strict=True) if j == "model"))
    draws = None
    if uncertainty is not None:
        index, weights = uncertainty
        positions = np.array([index[k] for k in keys])
        block = max(1, 400000 // len(positions))
        draws = estimate(p, stats, (weights[i : i + block, positions] for i in range(0, len(weights), block)))
        result["interval"] = interval_map(draws)
    return result, draws


def compare(pairs, uncertainty=None):
    if any(a["group"] != b["group"] for a, b in pairs):
        raise ValueError("Different source groups")
    info = dict(
        pairs=len(pairs),
        groups=len({a["group"] for a, _ in pairs}),
        evidence=audit([r for pair in pairs for r in pair], free=uncertainty is not None),
    )
    dist = {}
    for name in reader.ENGINES:
        info[name], dist[name] = evaluate(pairs, name, uncertainty)
    info["difference"] = {k: info["chinese"][k] - info["simple"][k] for k in FIELDS}
    if uncertainty is not None:
        dist["difference"] = dist["chinese"] - dist["simple"]
        info["difference"]["interval"] = interval_map(dist["difference"])
    return info, dist


def transfers(d, selected, settings):
    # Include the selected configuration by reusing its original result. Never give the same
    # historical item multiple votes in a within-configuration test.
    sets = defaultdict(list)
    for key, versions in selected.items():
        lookup = {k: v for k, v in versions.items() if k not in run.DIRECT}
        if d in genres.LABELS:
            j = settings[key]
            k = f"v{j:02d}"
            if k in lookup:
                raise ValueError("Primary variant counted twice")
            lookup[k] = versions["M"]
        for k, v in lookup.items():
            sets[k].append((versions["H"], v))
    out = {}
    for k, pairs in sorted(sets.items()):
        z, _ = compare(pairs)
        if d in genres.LABELS:
            z["setting"] = genres.CONFIGS[int(k[1:])]
        out[k] = z
    return out


def domain(d, uncertainty):
    params, records = inspect_rows(d)
    raw = sha256(c.path(d, "raw"))
    bundle = dict(dependencies=run.dependency(d), predictions=raw, parameters=params)
    save_json(c.path(d, "calibration"), bundle)
    result = dict(
        predictions=raw,
        development={k: v["dev_auc"] for k, v in params.items()},
        restrictions={k: v["gates"] for k, v in params.items()},
    )
    settings = {}
    if d in genres.LABELS:
        settings = {r["case"]: r["primary"] for r in genres.checked(d) if r["split"] == "test"}
    transfer = {}
    ci = None
    for split in run.HOLDOUT:
        selected = {k: v for k, v in records.items() if v["H"]["split"] == split}
        if not selected:
            continue
        pairs = [(p["H"], p["M"]) for p in selected.values()]
        info, res = compare(pairs, uncertainty if split == "test" else None)
        result[split] = info
        if split == "test":
            ci = res
            info.update(sensitivity.evaluate(d, selected, params["chinese"]))
            sensitivity.verify(info)
        others = transfers(d, selected, settings)
        if others:
            transfer[split] = others
    if ci is None or result["test"]["evidence"]["greedy"]["n"] != 2 * min(
        run.GREEDY_CAP, result["test"]["pairs"]
    ):
        raise ValueError("Missing primary test")
    if transfer:
        save_json(c.path(d, "detail"), transfer)
    print(
        d,
        result["test"]["pairs"],
        "pairs",
        result["test"]["chinese"]["auc"],
        result["test"]["evidence"]["exact"],
        len(transfer.get("test", {})),
        flush=True,
    )
    return result, ci


def aggregate(studies, draws, domains):
    rows = [studies[d]["test"] for d in domains]
    data = dict(domains=domains, pairs=sum(q["pairs"] for q in rows))
    for name in (*reader.ENGINES, "difference"):
        data[name] = {k: float(np.mean([q[name][k] for q in rows])) for k in FIELDS}
        data[name]["interval"] = interval_map(np.mean([draws[d][name] for d in domains], axis=0))
    data["evidence"] = dict(
        exact=float(np.mean([r["evidence"]["exact"] for r in rows])),
        token_accuracy=float(np.mean([r["evidence"]["token_accuracy"] for r in rows])),
        greedy={k: sum(r["evidence"]["greedy"][k] for r in rows) for k in rows[0]["evidence"]["greedy"]},
    )
    data.update(sensitivity.summary(rows))
    return data


@threadpool_limits.wrap(limits=1)
def summary():
    groups = sorted({r["group"] for d in c.NAMES for r in c.matrix(d) if r["split"] == "test"})
    index = {g: i for i, g in enumerate(groups)}
    weights = rand(c.VERSION, "intervals").exponential(size=(DRAWS, len(groups)))
    studies = {}
    draws = {}
    for d in c.NAMES:
        studies[d], draws[d] = domain(d, (index, weights))
    panels = {k: aggregate(studies, draws, v) for k, v in STRATA.items()}
    for k, r in panels.items():
        print(k, r["pairs"], r["chinese"]["auc"], r["simple"]["auc"], r["evidence"], flush=True)
    save_json(
        c.SUMMARY,
        dict(
            version=c.VERSION,
            draws=DRAWS,
            groups=len(index),
            panels=panels,
            domains=studies,
            archive=sha256(c.INVENTORY),
            training=sha256(c.TRAINING),
            settings=genres.CONFIGS,
        ),
    )


if __name__ == "__main__":
    summary()
