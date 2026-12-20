"""Replay grid search in the actual surfaces. Only the evaluation harness reads latent rewards."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .catalog import DATA, RESULTS, save_json
from .common import RAW, row, write
from .metrics import paired, rand

SIDES = ("spatial", "independent")
POSITIONS = np.asarray([(x, y) for x in range(11) for y in range(11)])
DIST = cdist(POSITIONS, POSITIONS)
RECENCY = np.exp(-DIST / 2)
IDENTITY = np.eye(121)
PRIORS = {0: IDENTITY, 1: np.exp(-0.5 * DIST**2), 2: np.exp(-0.5 * (DIST / 2) ** 2)}
REPEATS = 32


def surfaces():
    out = {}
    for kind in [0, 1]:
        obj = json.loads((RAW / f"grid_surface{kind + 1}.json").read_text(encoding="utf-8"))
        for env, points in obj.items():
            field = np.full(121, np.nan)
            for key, v in points.items():
                j = int(key)
                if tuple(POSITIONS[j]) != (v["x1"], v["x2"]):
                    raise ValueError("Unexpected coordinate order")
                field[j] = 100 * v["y"]
            if not np.isfinite(field).all() or field.min() < -1e-6 or field.max() > 100.000001:
                raise ValueError("Unexpected surface")
            out[kind, int(env)] = field
    if len(out) != 40:
        raise ValueError("Missing grid surface")
    return out


def verify_archive(maps, method):
    counts = Counter()
    with (RAW / f"grid_{method}.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            j = int(r["chosen"]) - 1
            if j != int(r["x"]) + 11 * int(r["y"]):
                raise ValueError("Invalid row-major source mapping")
            env = int(r["env"])
            matches = [i for i in (0, 1) if abs(maps[i, env][j] - float(r["z"])) < 1e-6]
            counts[
                r["kernel"] + "_" + ("kernel" + str(matches[0] + 1) if len(matches) == 1 else "ambiguous")
            ] += 1
    return dict(counts)


def display(points, scale):
    # Same rounding as Math.round(x) for the non-negative display.
    return np.maximum(0, np.floor(np.asarray(points) * scale / 100 + 5.5))


def cases(maps):
    with (RAW / "grid.csv").open(encoding="utf-8", newline="") as stream:
        for pid, r in enumerate(csv.DictReader(stream), 1):
            raw = json.loads(r["searchHistory"])
            kind = int(r["kernel"])
            target = ("mean", "best")[int(r["scenario"])]
            scales = json.loads(r["scale"])
            for j, env in enumerate(json.loads(r["envOrder"])):
                x, y, z, shown = (
                    np.array(raw[k][j]) for k in ("xcollect", "ycollect", "zcollect", "zcollectScaled")
                )
                if not len(x) == len(y) == len(z) == len(shown) or len(x) not in (21, 41):
                    raise ValueError("Bad action count")
                points = x * 11 + y
                field = maps[kind, env]
                noise = z - field[points]
                scale = scales[j]
                if max(abs(noise)) > 6 or not np.array_equal(display(z, scale), shown):
                    raise ValueError("Cannot reproduce historical feedback")
                subject = row(
                    "game-exploration",
                    "grid.csv",
                    f"{pid}/{j + 1}",
                    f"grid:{pid}",
                    dict(points=POSITIONS[points].tolist()),
                    year=2018,
                    condition=f"{kind}/{env}/{target}",
                )
                yield dict(
                    subject=subject,
                    actions=points,
                    field=field,
                    scale=scale,
                    displayed=shown,
                    noise=noise,
                    kind=kind,
                    env=env,
                    target=target,
                    stratum=f"{target}_{len(x) - 1}",
                )


class State:
    def __init__(self, scale):
        self.cov = PRIORS[scale].copy()
        self.mean = np.zeros(121)

    def update(self, action, displayed):
        # The agent knows only the displayed number. The 60–80 scale varies by round.
        z = ((displayed - 5) / 70 - 0.5) / 0.25
        v = self.cov[:, action].copy()
        inv = 1 / (self.cov[action, action] + 0.08**2)
        self.mean += v * (inv * (z - self.mean[action]))
        self.cov -= np.outer(v, v) * inv
        sd = np.sqrt(np.maximum(0, self.cov.diagonal()))
        return np.column_stack((self.mean, sd, RECENCY[action], IDENTITY[action]))


def learn(rows, policy):
    design = defaultdict(list)
    response = defaultdict(list)
    for r in rows:
        if r["subject"]["split"] != "train":
            continue
        state = State(r["kind"] + 1 if policy == "spatial" else 0)
        for i, j in enumerate(r["actions"][:-1]):
            design[r["stratum"]].append(state.update(j, r["displayed"][i]))
            response[r["stratum"]].append(r["actions"][i + 1])
    params = {}
    for stratum, observations in sorted(design.items()):
        x = np.stack(observations)
        ix = np.arange(len(x)), np.asarray(response[stratum])

        def objective(b):
            p = softmax(x @ b, axis=1)
            cost = 0.5 * b @ b - sum(np.log(p[ix]))
            p[ix] -= 1
            grad = np.einsum("ij,ijk->k", p, x) + b
            return cost, grad

        fit = minimize(
            objective,
            [1.0, 1.0, 1.0, 0.0],
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 12.0), (0.0, 12.0), (-12.0, 12.0), (-12.0, 12.0)],
            options={"ftol": 1e-11},
        )
        if not fit.success:
            raise ValueError(str(fit.message))
        params[stratum] = fit.x.tolist()
    return params


def simulate(r, policy, parameters, rep=0):
    key = r["subject"]["case"]
    rng = rand("grid-choice-v2", key, policy, rep)
    seq = [int(r["actions"][0])]
    state = State(r["kind"] + 1 if policy == "spatial" else 0)
    beta = np.asarray(parameters[r["stratum"]])
    for i, shock in enumerate(r["noise"][:-1]):
        current = seq[-1]
        # Reveal only the reward at the current tile. Reuse the human residual in time order.
        raw = math.floor(r["field"][current] + shock + 0.5)
        shown = max(0, math.floor(raw * r["scale"] / 100 + 5.5))
        if current == r["actions"][i] and shown != r["displayed"][i]:
            raise ValueError("Changed feedback at shared position")
        x = state.update(current, shown)
        prob = softmax(x @ beta)
        seq.append(int(rng.choice(121, p=prob)))
    return np.asarray(seq)


def utility(r, seq):
    selected = r["field"][seq[1:]]
    return float(np.mean(selected) if r["target"] == "mean" else np.max(selected))


def estimate(held):
    results = []
    for target in ("mean", "best"):
        data = [r for r in held if r["target"] == target]
        for policy in SIDES:
            for cluster in ("group", "map"):
                out = paired(
                    [r[cluster] for r in data],
                    [r["human"] for r in data],
                    [np.mean(r[policy]) for r in data],
                    ("grid", target, policy, cluster),
                    draws=5000,
                    tests=False,
                )
                out.pop("same", None)
                out.pop("ai_higher", None)
                results.append(dict(target=target, policy=policy, cluster=cluster, **out))
    return results


def build():
    maps = surfaces()
    rows = list(cases(maps))
    noise = np.concatenate([r["noise"] for r in rows])
    report = dict(
        source_check={p: verify_archive(maps, p) for p in ("gp", "bmt")},
        human_choices=int(len(noise)),
        surfaces=len(maps),
        rmse=float(np.sqrt(np.mean(noise**2))),
        residual_max=float(max(abs(noise))),
        episodes=len(rows),
        repeats=REPEATS,
    )
    print("grid audit", report, flush=True)
    report["coefficients"] = {p: learn(rows, p) for p in SIDES}
    held = []
    output = []
    for r in rows:
        s = r["subject"]
        is_test = s["split"] == "test"
        generated = {}
        rois = dict(
            case=s["case"],
            group=s["group"],
            target=r["target"],
            map=f"{r['kind']}_{r['env']}",
            horizon=len(r["actions"]) - 1,
            human=utility(r, r["actions"]),
        )
        for policy in SIDES:
            betas = report["coefficients"][policy]
            traces = [simulate(r, policy, betas, k) for k in range(REPEATS if is_test else 1)]
            generated[policy] = dict(points=POSITIONS[traces[0]].tolist())
            rois[policy] = [utility(r, seq) for seq in traces]
        if is_test:
            held.append(rois)
        output.append(
            dict(
                s,
                model="grid-spatial-v2",
                ai=generated["spatial"],
                alt_model="grid-independent-v2",
                alternative=generated["independent"],
            )
        )
    report["test"] = estimate(held)
    save_json(RESULTS / "grid-outcomes.json", report)
    write(DATA / "grid-outcomes.jsonl.gz", held)
    return output


def grid():
    with threadpool_limits(1):
        return build()
