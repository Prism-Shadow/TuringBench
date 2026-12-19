"""Report reward and exploration on human states, separately from response latency."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np

from . import choice_tasks as ct
from . import choice_values as cv
from .catalog import load_json, save_json, sha256
from .common import read, write

N = 5000
SEED = 74335992
BASELINES = ("human", "myopic", "posterior", "dynamic", "scaled_myopic", "scaled_posterior", "scaled_dynamic")
TIME = ("published", "empirical_scale")
TYPES = (
    "first",
    "interior",
    "last",
    "all",
    "all_latencies",
    "no_slow_game",
    "disagreement",
    "shared_change",
    "paper_change",
)
MOMENTS = ("first", "interior", "last", "all")


def path(mode):
    if mode not in ("baseline", "models"):
        raise ValueError("Unknown analysis")
    return ct.HOME / (mode + "-totals.jsonl.gz")


def sources(mode):
    paths = [ct.ARCHIVE] + ([ct.output(k) for k in ct.MODELS] if mode == "models" else [])
    return {p.name: sha256(p) for p in paths}


def orient(response, flip, tag):
    value = response[tag]
    return 1 - value if flip else value


def actions(row, systems):
    normal = row["comparison"]["published"]
    alt = row["comparison"]["empirical_scale"]
    yield "human", dict(action=row["human"])
    for param, reference in (("", normal), ("scaled_", alt)):
        for key in ("myopic", "posterior", "dynamic"):
            yield param + key, dict(action=reference[key])
    for k, model in systems.items():
        observed = model[row["case"]]
        final = model[row["last"]]

        def value(rec, key):
            return orient(rec, row["flip"], key)

        yield (
            k,
            dict(
                action=value(observed, "action"),
                p=value(observed, "p"),
                final=value(final, "action"),
                final_p=value(final, "p"),
                **{key: observed[key] for key in ("mass", "consistent", "letter_change", "line_change")},
            ),
        )


def selected(row):
    if row["ms"] >= 20000:
        return ("all_latencies",)
    names = ["all", "all_latencies"]
    if row["complete"]:
        names.append("no_slow_game")
    t = row["step"]
    names.append("first" if t == 1 else "last" if t == 10 else "interior")
    a, b = (row["comparison"][k] for k in TIME)
    if a["dynamic"] != b["dynamic"]:
        names.append("disagreement")
    if 1 < t < 10 and a["probe"] is not None:
        names.append("paper_change")
        if a["probe"] == b["probe"]:
            names.append("shared_change")
    return names


def per_item(row, systems):
    loss = lambda p: cv.opportunity(row["delta"], p)
    choices = dict(actions(row, systems))
    ref = loss(row["human"])
    normal, alt = (row["comparison"][k] for k in TIME)
    report = {
        "true_tie": float(row["delta"] == 0),
        "scale_disagreement": float(normal["dynamic"] != alt["dynamic"]),
    }
    for name, decision in choices.items():
        w = decision["action"]
        metrics = {
            "loss": loss(w),
            "excess": loss(w) - ref,
            "first_arm": w,
            "different": abs(w - row["human"]),
            "posterior_cost": cv.opportunity(normal["gap"], w),
            "scaled_cost": cv.opportunity(alt["gap"], w),
        }
        if name in systems:
            metrics.update(
                consistent=decision["consistent"],
                legal_mass=decision["mass"],
                letter_change=decision["letter_change"],
                line_change=decision["line_change"],
                sampled_loss=loss(decision["p"]),
                p=decision["p"],
                horizon_flips=abs(w - decision["final"]),
            )
        direction = normal["probe"]
        if direction is not None and 1 < row["step"] < 10:

            def trial(p):
                return 1 - abs(direction - p)

            metrics["explore"] = trial(w)
            if name in systems:
                metrics.update(
                    final_explore=trial(decision["final"]),
                    horizon=trial(w) - trial(decision["final"]),
                    probability=trial(decision["p"]),
                    final_probability=trial(decision["final_p"]),
                    p_shift=trial(decision["p"]) - trial(decision["final_p"]),
                )
        for key, value in metrics.items():
            report[f"{name}.{key}"] = value
    return report, choices


def timing(row, choices):
    if not (100 <= row["ms"] < 20000 and row["step"] >= 2):
        return
    for setting in TIME:
        z = row["comparison"][setting]["z"]
        yield setting, "close" if z <= 0.5 else "clear" if z >= 1.5 else None
    for name, choice in choices.items():
        if name in ct.MODELS:
            p = choice["p"]
            yield name, "close" if 0.4 <= p <= 0.6 else "clear" if p <= 0.1 or p >= 0.9 else None


def aggregate_one(rowset, systems):
    per_person = defaultdict(lambda: defaultdict(Counter))
    moment = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    multiplicities = Counter((r["case"], scope) for r in rowset for scope in selected(r))
    for row in rowset:
        group = row["group"]
        metrics, choices = per_item(row, systems)
        for scope in selected(row):
            include_probe = scope in ("paper_change", "shared_change")
            stats = per_person[group][scope]
            freq = 1 / multiplicities[row["case"], scope]
            stats["n"] += 1
            stats["states"] += freq
            for field, x in metrics.items():
                if (
                    field.rsplit(".", 1)[-1]
                    in {"explore", "final_explore", "horizon", "probability", "final_probability", "p_shift"}
                    and not include_probe
                ):
                    continue
                stats[field] += x
                if field.endswith((".loss", ".horizon", ".explore", ".excess")):
                    stats["unique." + field] += x * freq
        for kind, label in timing(row, choices):
            if label:
                moment[group][kind][row["step"]][label].append(math.log(row["ms"]))
    for group in sorted(per_person):
        clocks = {}
        for name in (*TIME, *systems):
            strata = [r for r in moment[group][name].values() if r["close"] and r["clear"]]
            if not strata:
                continue
            c, e = ({s: sum(len(r[s]) for r in strata)} for s in ("close", "clear"))

            def mean(logs):
                return sum(logs) / len(logs)

            effect = mean([mean(r["close"]) - mean(r["clear"]) for r in strata])
            clocks[name] = dict(effect=effect, layers=len(strata), **c, **e)
        yield dict(group=group, stats=per_person[group], time=clocks)


def aggregate(mode):
    systems = {m: ct.results(m) for m in ct.MODELS} if mode == "models" else {}
    all_rows = list(read(ct.EXPOSURES))
    out = []
    for task in (1, 2):
        sample = [r for r in all_rows if r["task"] == task]
        out.extend(dict(task=task, **row) for row in aggregate_one(sample, systems))
    if len({r["group"] for r in out}) != len(out):
        raise ValueError("Merged subjects")
    write(path(mode), out)
    print(mode, len(out), "participants in separate files", flush=True)


def paired_time(summaries, tag, weights):
    records = [r["time"].get(tag) for r in summaries]
    chosen = np.array([r is not None for r in records])
    complete = [r for r in records if r is not None]
    if not complete:
        return dict(groups=0)
    values = np.array([r["effect"] for r in complete])
    w = weights[:, chosen]
    w = w[w.sum(1) > 0]
    ratio = np.exp((w @ values) / w.sum(1))
    return dict(
        groups=sum(1 for r in complete),
        layers=sum(r["layers"] for r in complete),
        close=sum(r["close"] for r in complete),
        clear=sum(r["clear"] for r in complete),
        ratio=float(np.exp(values.mean())),
        interval=np.quantile(ratio, [0.025, 0.975]).tolist() if len(complete) >= 2 else None,
        draws=len(ratio),
    )


def estimates(summaries, scope, weights):
    subset = [r["stats"].get(scope) for r in summaries]
    chosen = np.array([r is not None for r in subset])
    entries = [a for a in subset if a is not None]
    if not entries:
        return dict(n=0, groups=0)
    fields = sorted(set(entries[0]) - {"n", "states"})
    if not all(sorted(set(a) - {"n", "states"}) == fields for a in entries):
        raise ValueError("Mixed schemas")
    data = np.array([[a[k] for k in ["n", "states", *fields]] for a in entries], dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite input")
    unique = np.array([k.startswith("unique.") for k in fields], dtype=int)
    denom = data.sum(0)
    metric = denom[2:] / denom[unique]
    result = dict(
        n=int(denom[0]),
        states=int(round(denom[1])),
        groups=len(entries),
        mean=dict(zip(fields, metric.tolist(), strict=True)),
    )
    w = weights[:, chosen]
    w = w[w.sum(1) > 0]
    if len(entries) >= 2:
        # Equal-state diagnostic has fixed multiplicities. Do not use a person CI for its unique-state mean.
        band = [k for k in fields if not k.startswith("unique.")]
        boot = w @ data[:, [0, *[2 + fields.index(k) for k in band]]]
        limits = np.quantile(boot[:, 1:] / boot[:, :1], [0.025, 0.975], axis=0)
        result.update(draws=len(boot), interval=dict(zip(band, limits.T.tolist(), strict=True)))
    return result


def summary(mode):
    people = list(read(path(mode)))
    meta = load_json(ct.ARCHIVE)
    data = {}
    for task in (1, 2):
        part = [r for r in people if r["task"] == task]
        n = len(part)
        ref = meta["summary"][str(task)]
        if n != ref["people"] or len({r["group"] for r in part}) != n:
            raise ValueError("Group mismatch")
        weights = np.random.default_rng(SEED + task).multinomial(n, [1.0 / n] * n, size=N)
        phases = {k: estimates(part, k, weights) for k in TYPES}
        if (
            phases["all"]["n"] != ref["analyzed"]
            or phases["all_latencies"]["n"] != ref["n"]
            or phases["no_slow_game"]["n"] != ref["clean"]
        ):
            raise ValueError("Opportunity mismatch")
        times = {k: paired_time(part, k, weights) for k in (*TIME, *(ct.MODELS if mode == "models" else ()))}
        data[str(task)] = dict(actions=phases, time=times)
    if mode == "models":
        previous = load_json(ct.HOME / "baseline.json")["experiments"]
        for task, collection in data.items():
            for scope, block in collection["actions"].items():
                original = previous[task]["actions"][scope]
                if block["n"] != original["n"] or any(
                    abs(block["mean"][k] - val) > 1e-10 for k, val in original.get("mean", {}).items()
                ):
                    raise ValueError("Baseline has changed")
    save_json(
        ct.HOME / (mode + ".json"),
        dict(
            version=ct.VERSION,
            draws=N,
            seed=SEED,
            inputs=sources(mode),
            sha256=sha256(path(mode)),
            experiments=data,
        ),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("aggregate", "summary"))
    parser.add_argument("mode", choices=("baseline", "models"))
    args = parser.parse_args()
    with threadpool_limits(1):
        (aggregate if args.stage == "aggregate" else summary)(args.mode)
