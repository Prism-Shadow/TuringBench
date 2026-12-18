"""Release action-only measurements, evaluate next-step forecasts and replay sequence detectors."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import mean

from . import actions, compare, quality, transfer
from .agent_inputs import (
    COOP,
    GRID,
    NAV,
    POLICIES,
    PROMPTS,
    PUBLIC,
    SEQUENCES,
    STATIC,
    TURNS,
    TYPING,
)
from .agent_policy import stamp, static_path
from .agent_worlds import sequence_path
from .catalog import RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import read, uid, write
from .evidence import calibrated
from .metrics import grouped_metrics, paired

DOMAINS = tuple(dict.fromkeys((*SEQUENCES, *STATIC)))
TASKS = {"actions-" + d: d for d in SEQUENCES}


def decisions():
    grouped = defaultdict(lambda: defaultdict(list))
    files = [read(static_path(m)) for m in POLICIES]
    versions = {m: stamp(m, sha256(PROMPTS)) for m in POLICIES}
    for i, values in enumerate(zip(read(PROMPTS), *files, strict=True)):
        q = values[0]
        v = {k: q[k] for k in ("index", "actual", "baseline", "meta")}
        v["forecasts"] = {}
        for m, p in zip(POLICIES, values[1:], strict=True):
            if p["offset"] != i or p["version"] != versions[m] or len(p["prob"]) != len(q["options"]):
                raise ValueError("Inconsistent action request")
            if abs(sum(p["prob"]) - 1) > 1e-5 or not 0 <= p["choice"] < len(p["prob"]):
                raise ValueError("Invalid probabilities")
            v["forecasts"][m] = {k: p[k] for k in ("choice", "prob", "mass", "agrees")}
        grouped[q["case"]][q["kind"]].append(v)
    return grouped


def collect(d, lookup):
    columns = schema(d)["columns"]
    base = {q["case"]: q for q in matrix(d, ["test"])}
    source = {NAV: "navigation", GRID: "games", **{k: "turntaking" for k in TURNS}}
    raw = (
        {q["case"]: q for q in read("work/" + source[d] + ".jsonl.gz") if q["case"] in base}
        if d in source
        else {}
    )
    extras = defaultdict(lambda: defaultdict(list))
    if d in (GRID, NAV):
        for m in POLICIES:
            for item in read(sequence_path(d, m)):
                extras[item["case"]][m].append(item)
    for key, r in base.items():
        row = dict(case=key)
        if d in STATIC:
            row["decisions"] = dict(lookup.pop(key))
        if d not in source:
            yield row
            continue
        paired_input = raw.pop(key)
        human = actions.features(paired_input["human"], d)
        if vector(columns, human) != r["x"][0]:
            raise ValueError("Different participant sequence")
        outputs = {}
        if d in TURNS:
            states = paired_input["human"]["state"]
            jobs = row["decisions"]["main"]
            if [q["actual"] for q in jobs] != paired_input["human"]["actions"]:
                raise ValueError("Misaligned chat windows")
            for name in POLICIES:
                outputs[name] = [dict(actions=[q["forecasts"][name]["choice"] for q in jobs], state=states)]
        else:
            sim = extras.pop(key)
            if set(sim) != set(POLICIES) or any(len(b) != (2 if d == GRID else 1) for b in sim.values()):
                raise ValueError("Wrong number of generated routes")
            row["diagnostics"] = {name: [v["choices"] for v in seq] for name, seq in sim.items()}
            for name, seq in sim.items():
                outputs[name] = [v["generated"] for v in seq]
            first = sim[POLICIES[0]][0]
            if d == NAV:
                outputs["semantic"] = [first["semantic"]]
                row["menu"] = {k: first[k] for k in ("visible", "complete", "visible_share", "degree")}
                if any(
                    v["semantic"] != first["semantic"] or any(v[k] != a for k, a in row["menu"].items())
                    for seq in sim.values()
                    for v in seq
                ):
                    raise ValueError("Choice set control changed")
            else:
                row["score"] = {k: first[k] for k in ("target", "map", "baseline")}
                for m, seq in sim.items():
                    if [s["mirror"] for s in seq] != [0, 1] or any(
                        s["baseline"] != first["baseline"] for s in seq
                    ):
                        raise ValueError("Mismatched surface run")
                    row["score"][m] = [v["reward"] for v in seq]
        row["trials"] = {}
        for name, traces in outputs.items():
            measured = [actions.features(v, d) for v in traces]
            row["trials"][name] = [
                dict(x=vector(columns, v), checks=quality.check_pair({"domain": d}, [human, v]))
                for v in measured
            ]
        yield row
    if extras or raw:
        raise ValueError("Extra tasks")


def package():
    static = decisions()
    index = {}
    for d in DOMAINS:
        target = PUBLIC / (d + ".jsonl.gz")
        rows = list(collect(d, static))
        write(target, rows)
        index[d] = dict(windows=len(rows), sha256=sha256(target), base=schema(d)["sha256"])
        print("published", d, len(rows))
    if static:
        raise ValueError("Unmatched records")
    save_json(PUBLIC / "index.json", index)


def records(d):
    meta = load_json(PUBLIC / "index.json")[d]
    path = PUBLIC / (d + ".jsonl.gz")
    if meta["sha256"] != sha256(path) or meta["base"] != schema(d)["sha256"]:
        raise ValueError("Stale measurements")
    for v, r in zip(read(path), matrix(d, ["test"]), strict=True):
        if r["case"] != v["case"]:
            raise ValueError("Mismatched sequence")
        if d in SEQUENCES:
            v["trials"]["human"] = [dict(x=r["x"][0])]
            v["trials"]["primary"] = [dict(x=r["x"][1], checks=r["checks"])]
        yield dict(**v, group=r["group"])


def items(name, raw=False):
    if raw:
        raise ValueError("No raw text model for events")
    for v in records(TASKS[name]):
        for k, views in sorted(v["trials"].items()):
            for j, t in enumerate(views):
                yield dict(uid=uid(name, v["case"], k, j), case=v["case"], model=k, index=j, x=t["x"])


def forecast(d, model, rows, contrast, subset):
    scores = []
    labels = Counter()
    choices = Counter()
    masses, agreement = [], []
    errors, base_errors = [], []
    for r in rows:
        main = r["decisions"]["main"]
        other = r["decisions"].get("masked", []) if contrast else [None] * len(main)
        correct, baseline = [], []
        for query, masked in zip(main, other, strict=True):
            if subset == "start" and query["index"] != 0:
                continue
            if subset == "near" and not query["meta"]["near"]:
                continue
            if masked and (masked["index"] != query["index"] or masked["actual"] != query["actual"]):
                raise ValueError("Unpaired teammate control")
            ans = query["forecasts"][model]
            ref = masked["forecasts"][model]["choice"] if masked else query["baseline"]
            true = query["actual"]
            labels[true] += 1
            choices[ans["choice"]] += 1
            baseline.append(int(ref == true))
            correct.append(int(ans["choice"] == true))
            agreement.append(ans["agrees"])
            masses.append(ans["mass"])
            errors.append(sum((p - int(i == true)) ** 2 for i, p in enumerate(ans["prob"])))
            base_errors.append(2 * int(ref != true))
        if correct:
            scores.append((r["group"], mean(baseline), mean(correct)))
    if not scores:
        return None
    value = paired(*zip(*scores), (d, "forecast", model, contrast, subset), draws=1000, tests=False)
    value["baseline_accuracy"] = value.pop("human")
    value["top1_accuracy"] = value.pop("ai")
    return dict(
        domain=d,
        model=model,
        versus="masked" if contrast else "simple",
        subset=subset,
        actions=len(masses),
        mean_mass=mean(masses),
        agreement=mean(agreement),
        observed=dict(labels),
        chosen=dict(choices),
        brier_sum=mean(errors),
        hard_base_brier_sum=mean(base_errors),
        **value,
    )


def slices(d, rows):
    yield "all", rows
    if d == NAV:
        for key in ("visible", "complete"):
            yield key, [r for r in rows if r["menu"][key]]
        yield "short", [r for r in rows if r["menu"]["degree"] <= 16]
    if d == GRID:
        for k in ("mean", "best"):
            yield k, [r for r in rows if r["score"]["target"] == k]


def compare_actions(d, scope, subset):
    fields = defaultdict(list)
    names = schema(d)["checks"]
    for v in subset:
        for model, variants in v["trials"].items():
            if model == "human":
                continue
            for k, pair in variants[0]["checks"].items():
                fields[model, k].append((v["group"], pair[0], mean(a["checks"][k][1] for a in variants)))
    for (model, k), samples in fields.items():
        stat = paired(*zip(*samples), (d, scope, model, k), draws=1000, tests=False)
        yield dict(domain=d, model=model, split="test", lang=scope, key=k, measure=names[k], **stat)


def grid_results(rows):
    for target, subset in list(slices(GRID, rows))[1:]:
        for model in POLICIES:
            for cluster in ("group", "map"):
                for view in ("both", "original", "mirror"):
                    sample = []
                    for r in subset:
                        v = r["score"]
                        k = r["group"] if cluster == "group" else v["map"]
                        machine = mean(v[model]) if view == "both" else v[model][int(view == "mirror")]
                        sample.append((k, v["baseline"], machine))
                    out = paired(*zip(*sample), ("grid-transfer", target, cluster), draws=1000, tests=False)
                    yield dict(target=target, model=model, cluster=cluster, view=view, **out)


def diagnose(d, rows):
    out = {}
    if d == NAV:
        out["menu"] = dict(
            windows=len(rows),
            first=sum(r["menu"]["visible"] for r in rows),
            complete=sum(r["menu"]["complete"] for r in rows),
            share=mean(r["menu"]["visible_share"] for r in rows),
        )
    for k in POLICIES:
        tasks = [v for r in rows for trace in r["diagnostics"][k] for v in trace]
        out[k] = dict(
            decisions=len(tasks),
            mean_choices=mean(t[0] for t in tasks),
            mean_mass=mean(t[1] for t in tasks),
            agreement=mean(t[2] for t in tasks),
        )
    return out


def summary():
    forecasts, signals, origin = [], [], []
    runs = {}
    for d in DOMAINS:
        rows = list(records(d))
        if d in STATIC:
            subsets = ["all"] + (["start"] if d == TYPING else ["near"] if d == COOP else [])
            for model in POLICIES:
                for sub in subsets:
                    for masked in [False, True] if d == COOP else [False]:
                        result = forecast(d, model, rows, masked, sub)
                        if result:
                            forecasts.append(result)
        if d in (GRID, NAV):
            runs[d] = diagnose(d, rows)
        if d == GRID:
            runs["rewards"] = list(grid_results(rows))
        if d not in SEQUENCES:
            continue
        for scope, part in slices(d, rows):
            if part:
                signals.extend(compare_actions(d, scope, part))
        dataset = "actions-" + d
        jobs = list(items(dataset))
        for engine in ("reference", "lora"):
            cal = transfer.calibration(d, engine)
            margins = transfer.predictions(dataset, engine, d, jobs)
            lookup = {
                (q["case"], q["model"], q["index"]): calibrated(z, cal)
                for q, z in zip(jobs, margins, strict=True)
            }
            for model in sorted(rows[0]["trials"]):
                if model == "human":
                    continue
                groups = []
                p = []
                for r in rows:
                    for j in range(len(r["trials"][model])):
                        groups.extend([r["group"]] * 2)
                        p.extend([lookup[r["case"], "human", 0], lookup[r["case"], model, j]])
                val, _ = grouped_metrics([0, 1] * (len(p) // 2), p, groups, cal, 1000)
                origin.append(dict(domain=d, engine=engine, model=model, windows=len(rows), **val))
    compare.export(RESULTS / "actions-outcomes.csv", signals)
    save_json(RESULTS / "actions.json", dict(episodes=runs, forecast=forecasts, attribution=origin))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["package", "infer", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--base")
    a = p.parse_args()
    if a.stage == "package":
        package()
    elif a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, TASKS, items)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
