"""Grouped test on document context. Publish only aggregate statistics from KaVE."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import numpy as np

from . import resume_archive as src
from . import resume_context as state
from .catalog import RESULTS, save_json
from .common import SEED, uid

DRAWS = 4000
SEED_TAG = "edit-returns-v1"
DEST = RESULTS / "document-returns.json"
PRIMARY = ("top1_gain", "brier_gain")


def load():
    obs = []
    audit = Counter()
    groups = []
    for key, _ in sorted(src.ordered(), key=lambda z: uid(SEED_TAG, z[0])):
        block = [r for v in src.rows(key) for r in state.opportunities(v, audit)]
        if block:
            groups.extend([audit["participants"]] * len(block))
            obs.extend(block)
            audit["participants"] += 1
    state.verify(audit)
    if audit["edits"] != 485621 or audit["candidates_3"] != len(obs):
        raise ValueError("Different source or cohort")
    return obs, np.asarray(groups), audit


def predict(values, y, g):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    if set(values) != set(state.POLICIES) or len(np.unique(g)) < 10:
        raise ValueError("Incomplete inputs")
    n = len(y)
    out = {k: np.full((n, 4), np.nan) for k in (*state.POLICIES, "constant")}
    for fold in range(5):
        mask = g % 5 == fold
        part = y[~mask]
        if not mask.any() or set(part) != set(range(4)) or set(g[mask]) & set(g[~mask]):
            raise ValueError("Invalid fold")
        out["constant"][mask] = (np.bincount(part, minlength=4) + 1) / (len(part) + 4)
        for k, x in values.items():
            if not np.isfinite(x).all():
                raise ValueError("Unexpected input")
            with threadpool_limits(1):
                m = HistGradientBoostingClassifier(
                    max_iter=85,
                    max_leaf_nodes=15,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=SEED,
                )
                m.fit(x[~mask], part)
                out[k][mask] = m.predict_proba(x[mask])
    if any(not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1) for p in out.values()):
        raise ArithmeticError("Invalid probabilities")
    return out


def measures(history, y, probabilities):
    n = len(history)
    data = {}

    def order(name, scores):
        # Recommending "another" does not name a document. Stable sorting favors recency.
        picks = np.argsort(-scores[:, :3], axis=1, kind="stable")
        data[name + "_top1"] = picks[:, 0] == y
        data[name + "_top2"] = (picks[:, :2] == y[:, None]).any(axis=1)
        for j in range(3):
            data[name + "_first_" + str(j)] = picks[:, 0] == j

    order("last", np.zeros((n, 3)))
    order("skip_closed", np.array([[int(s != 2) for s in v.statuses] for v in history]))
    order("frequency", np.array([v.counts for v in history]))
    order("transition", np.array([v.jumps for v in history]))
    onehot = np.eye(4)[y]
    for j in range(4):
        data["observed_" + str(j)] = onehot[:, j]
    for key, p in probabilities.items():
        order(key, p)
        data[key + "_brier"] = np.square(onehot - p).sum(axis=1)
        data[key + "_top4way"] = p.argmax(axis=1) == y
        for j in range(4):
            data[key + "_chosen_" + str(j)] = p.argmax(axis=1) == j
            data[key + "_mean_" + str(j)] = p[:, j]
    data["top1_gain"] = data["events_top1"].astype(int) - data["last_top1"].astype(int)
    data["skip_gain"] = data["events_top1"].astype(int) - data["skip_closed_top1"].astype(int)
    data["brier_gain"] = data["events_brier"] - data["edits_brier"]
    data["rank_two_gain"] = data["events_top2"].astype(int) - data["last_top2"].astype(int)
    data["moved"] = ~data["events_first_0"]
    data["gained"] = data["events_top1"] & ~data["last_top1"]
    data["lost"] = data["last_top1"] & ~data["events_top1"]
    data["event_gain"] = data["events_brier"] - data["sequence_brier"]
    if np.any(data["last_top1"] != (y == 0)) or np.any(data["last_top2"] != (y < 2)):
        raise ValueError("Invalid recency baseline")
    return data


def estimate(data, group, mask, weights):
    k = np.flatnonzero(mask)
    n = len(k)
    ng = len(set(group[k]))
    result = dict(steps=n, participants=ng)
    if ng < 10 or n < 100:
        return result
    cols = tuple(data)
    totals = np.zeros((weights.shape[1], len(cols) + 1))
    values = np.column_stack([data[t][k] for t in cols] + [np.ones(n)])
    np.add.at(totals, group[k], values)
    means = totals.sum(axis=0)[:-1] / n
    result["estimates"] = dict(zip(cols, means.tolist(), strict=True))
    subjects = totals[totals[:, -1] > 0]
    subject_mean = (subjects[:, :-1] / subjects[:, -1:]).mean(axis=0)
    result["equal_participant"] = dict(zip(cols, subject_mean.tolist(), strict=True))
    draws = weights @ totals
    draws = draws[draws[:, -1] > 0]
    normalized = draws[:, :-1] / draws[:, -1:]
    intervals = np.quantile(normalized, [0.025, 0.975], axis=0).T.tolist()
    result["draws"] = len(normalized)
    result["interval"] = dict(zip(cols, intervals, strict=True))
    result["n_actions"] = {
        t: int(data[t][k].sum())
        for t in data
        if t.endswith(("_top1", "_top2", "_first_0"))
        or t in {"moved", "gained", "lost"}
        or t.startswith("observed_")
    }
    for key in PRIMARY:
        j = cols.index(key)
        rest = totals.sum(axis=0) - subjects
        left_out = rest[:, j] / rest[:, -1]
        result.setdefault("limits", {})[key] = dict(
            omit_one=[float(left_out.min()), float(left_out.max())],
            conservative=np.quantile(normalized[:, j], [0.0125, 0.9875]).tolist(),
        )
    return result


def run():
    from threadpoolctl import threadpool_limits

    obs, group, audit = load()
    history = [q for q, _, _ in obs]
    y = np.asarray([j for _, j, _ in obs])
    gap = np.asarray([t for _, _, t in obs])
    status = np.asarray([v.status for v in history])
    n = audit["participants"]
    print("Eligible transitions", len(obs), "users", n, flush=True)
    values = {k: np.asarray([v.features[k] for v in history], float) for k in state.POLICIES}
    pred = predict(values, y, group)
    data = measures(history, y, pred)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), DRAWS)
    panels = {
        "all": np.ones(len(y), bool),
        "named": y < 3,
        "quick": gap <= 60 * state.MICROS,
        **{key: status == j for j, key in enumerate(state.STATES)},
    }
    with threadpool_limits(1):
        results = {k: estimate(data, group, mask, weights) for k, mask in panels.items()}
    if sum(results[k]["steps"] for k in state.STATES) != len(obs):
        raise ValueError("Incomplete status categories")
    base = results["all"]
    if any(abs(base["estimates"][k] - fmean(v)) > 1e-10 for k, v in data.items()):
        raise ValueError("Participant aggregation disagrees with global totals")
    save_json(
        DEST,
        dict(
            version=SEED_TAG,
            archive=src.HASH,
            folds=5,
            seed=SEED,
            draws=DRAWS,
            audit=dict(audit),
            panels=results,
            features={k: v.shape[1] for k, v in values.items()},
        ),
    )
    print(base["limits"], flush=True)


if __name__ == "__main__":
    run()
