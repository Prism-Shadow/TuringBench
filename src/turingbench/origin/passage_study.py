"""Calibrate and replay the independent-window reader from its anonymous numerical ledger."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from statistics import mean

import numpy as np

from . import groupcheck, metrics, passage_inputs, passage_train, review_metrics
from . import passages as p
from .catalog import ARTIFACTS, load_json, matrix, save_json, schema, sha256
from .decision import gates
from .public_review import summary
from .writing import TEXT_DOMAINS

SOURCES = ("human", "ai")
SCORES = ("auc", "brier", "ece", "coverage", "issued_fpr", "issued_tpr", "human_as_human", "model_as_human")
MAIN = ("native", "equal", "stripped")
DRAWS = 1000


def sections(d):
    rows = passage_inputs.recorded(d)
    claimed = {v["case"]: (v["group"], v["split"]) for v in matrix(d, ("cal", "test", "external"))}
    if claimed != {v["case"]: (v["group"], v["split"]) for v in rows}:
        raise ValueError("Passage partition or group changed")
    for row in rows:
        if row["split"] == "cal" and (
            set(row["views"]) != {"native"} or set(row["views"]["native"]) != set(SOURCES)
        ):
            raise ValueError("Unexpected calibration input")
        for name, items in row["views"].items():
            if not set(SOURCES) <= set(items):
                raise ValueError("Missing paired observation")
            for v in items.values():
                if v["domain"] != d or [b - a for a, b in p.ranges(v["units"])] != [x for x, _ in v["parts"]]:
                    raise ValueError("Unmatched window")
            if name in {"mixed", "equal"} and len({v["units"] for v in items.values()}) != 1:
                raise ValueError("Unequal lengths")
    return rows


def fit_calibration(d, rows):
    if not rows or any(r["split"] != "cal" for r in rows):
        raise ValueError("Require calibration-only pairs")
    s = schema(d)
    if len(rows) != s["counts"]["cal"]:
        raise ValueError("Missing calibration data")
    info = load_json(passage_train.HISTORY)
    if (
        info["data"][d]["data_sha256"] != s["sha256"]
        or info["adapter_sha256"] != sha256(p.MODEL / "adapter_model.safetensors")
        or info["version"] != p.VERSION
    ):
        raise ValueError("Changed passage adapter")
    obs = [(r["group"], *[p.score(r["views"]["native"][k]["parts"])[0] for k in SOURCES]) for r in rows]
    y = np.tile([0, 1], len(obs))
    z = [v for g, h, m in obs for v in (h, m)]
    dev = info["epochs"][info["best"]]["dev"]["domains"][d]["auc"]
    cal = metrics.calibrate(y, z)
    balanced = metrics.probability(cal, z)
    cal.update(
        data=s["sha256"],
        weights=info["adapter_sha256"],
        version=p.VERSION,
        dev_auc=dev,
        languages=load_json(ARTIFACTS / "calibration" / (d + ".json"))["languages"],
        blockers=gates(dev, s, cal),
        ranks=groupcheck.calibrators(obs),
        **metrics.thresholds(y, balanced),
    )
    return cal


def calibrate():
    for d in sorted(TEXT_DOMAINS):
        rows = [r for r in sections(d) if r["split"] == "cal"]
        cfg = fit_calibration(d, rows)
        save_json(p.CAL / (d + ".json"), cfg)
        print(d, "groups", len(cfg["ranks"]["human"]), "slope", round(cfg["slope"], 5), flush=True)


def verify(d, rows):
    cfg = load_json(p.CAL / (d + ".json"))
    expected = fit_calibration(d, [r for r in rows if r["split"] == "cal"])
    fields = ("offset", "slope", "high", "low")
    if {k: v for k, v in cfg.items() if k not in fields} != {
        k: v for k, v in expected.items() if k not in fields
    }:
        raise ValueError("Changed calibration, groups or weights")
    np.testing.assert_allclose([cfg[k] for k in fields], [expected[k] for k in fields], rtol=0, atol=1e-8)
    return cfg


def review(v, cfg):
    return p.vote(v["parts"], cfg, script=v["script"], route=v.get("route"))


def evidence_audit(rows, cfg):
    n = total = mixed = multi = neutralized = 0
    peak = 0.0
    for r in rows:
        for k in SOURCES:
            v = r["views"]["native"][k]
            parts = v["parts"]
            n += 1
            ledger = p.ledger(parts, cfg, 0.5)
            accepted = review(v, cfg)
            total += len(parts)
            items = ledger["items"]
            peak = max(peak, abs(accepted["probability"] - ledger["probability"]))
            if len(parts) > 1:
                multi += 1
                mixed += int(min(t["effect"] for t in items) < 0 < max(t["effect"] for t in items))
            if parts and abs(math.fsum(t["weight"] for t in items) - 1) > 1e-12:
                raise ValueError("Changed sum of weights")
            for j, t in enumerate(items):
                neutral = parts[:j] + [[t["units"], 0.0]] + parts[j + 1 :]
                new = p.ledger(neutral, cfg, 0.5)
                peak = max(peak, abs(new["probability"] - t["neutral"]))
                neutralized += 1
    if peak > 1e-10:
        raise ArithmeticError("Evidence did not fully determine probability")
    return dict(n=n, total=total, multi=multi, both_signs=mixed, checked=neutralized, max_error=peak)


def evaluate(rows, name, key, cfg, draws):
    obs = [(r["group"], y, r["views"][name][side]) for r in rows for y, side in enumerate(("human", key))]
    y = np.asarray([k for _, k, _ in obs])
    groups = [g for g, _, _ in obs]
    reviews = [review(v, cfg) for _, _, v in obs]
    probs = [v["probability"] for v in reviews]
    labels = [v["decision"] for v in reviews]
    report, dist = review_metrics.assess(y, probs, groups, cfg["high"], labels, draws)
    failed = {g for (g, t, v), res in zip(obs, labels, strict=True) if t == 0 and res == "model"}
    first = groups[0]
    if not first:
        raise ValueError("Missing group")
    g = sorted(set(groups))
    risk = summary(g, [dict(any_false_alarm=int(k in failed)) for k in g], draws)
    report.update(
        empty=sum(not v["parts"] for _, _, v in obs),
        seen_any=sum(bool(v["seen"]) for _, _, v in obs),
        seen_all=sum(v["seen"] == len(v["parts"]) and v["seen"] > 0 for _, _, v in obs),
        groups_affected=len(failed),
        group_fpr=risk["means"]["any_false_alarm"],
        group_interval=risk["interval"].get("any_false_alarm"),
        calibration=metrics.calibration_bins(y, probs),
    )
    return report, dist


def swaps(items, cfg):
    a, b = (items[k] for k in SOURCES)
    if [u for u, _ in a["parts"]] != [u for u, _ in b["parts"]] or not 2 <= len(a["parts"]) <= 6:
        raise ValueError("Expected at least two paired, equal-length windows")
    k = len(a["parts"])
    steps = []
    for j in range(k + 1):
        parts = b["parts"][:j] + a["parts"][j:]
        script = (
            a["script"]
            if j == 0
            else b["script"]
            if j == k
            else (a["script"] if a["script"] == b["script"] else "unknown")
        )
        result = p.vote(parts, cfg, script=script)
        steps.append(
            dict(
                raw=p.score(parts)[0],
                fraction=sum(u for u, _ in parts[:j]) / a["units"],
                probability=result["probability"],
                model=result["decision"] == "model",
                human=result["decision"] == "human",
                uncertain=result["decision"] == "uncertain",
            )
        )
    changes = [v["raw"] - u["raw"] for u, v in zip(steps, steps[1:])]
    ranks = [float(t > 0) + 0.5 * float(t == 0) for t in changes]
    return steps, dict(
        ranking=mean(ranks),
        increase=mean(int(x > 0) for x in changes),
        tie=mean(int(x == 0) for x in changes),
        strictly_increasing=int(all(x > 0 for x in changes)),
        mean_margin_change=mean(changes),
    )


def mixed(rows, cfg, draws):
    grouped = defaultdict(list)
    values = []
    keys = []
    for r in rows:
        if "mixed" not in r["views"]:
            continue
        steps, score = swaps(r["views"]["mixed"], cfg)
        values.append(score)
        keys.append(r["group"])
        for index, t in enumerate(steps):
            grouped[len(steps) - 1, index].append((r["group"], t))
    if not values:
        return None
    out = []
    for (n, j), vals in sorted(grouped.items()):
        out.append(dict(pieces=n, changed=j, **summary([g for g, v in vals], [v for g, v in vals], draws)))
    return dict(replacements=out, aggregate=summary(keys, values, draws))


def domain(d, draws):
    rows = sections(d)
    cfg = verify(d, rows)
    from .challenge_files import MODELS

    samples = []
    distributions = {}
    output = {}
    for split in ("test", "external"):
        selected = [r for r in rows if r["split"] == split]
        if not selected:
            continue
        output[split] = dict(evidence=evidence_audit(selected, cfg), mixed=mixed(selected, cfg, draws))
        pairs = sorted(
            {
                (name, k)
                for r in selected
                for name, v in r["views"].items()
                if name != "mixed"
                for k in v
                if k != "human"
            }
        )
        for name, key in pairs:
            subset = [r for r in selected if key in r["views"].get(name, {})]
            stats, dist = evaluate(subset, name, key, cfg, draws)
            samples.append(
                dict(view=name, source=key, split=split, missing=len(selected) - len(subset), **stats)
            )
            if split == "test" and ((name in MAIN and key == "ai") or key in MODELS):
                distributions[name, key] = (stats, dist)
        subset = [r for r in selected if all(not r["views"]["native"][k]["seen"] for k in SOURCES)]
        if subset:
            stats, _ = evaluate(subset, "native", "ai", cfg, draws)
            samples.append(
                dict(view="no_seen", source="ai", split=split, missing=len(selected) - len(subset), **stats)
            )
    save_json(p.OUTPUT / (d + ".json"), dict(domain=d, scores=samples, checks=output))
    return distributions


def archives(draws):
    """Hold the main calibration fixed, changing only the source of the task."""
    from . import transfer_cases as cases

    results = {}
    for tag, d in sorted(passage_inputs.ARCHIVES.items()):
        cfg, _ = p.configuration(d)
        source = {r["case"]: r for r in cases.observations(tag)}
        rows = passage_inputs.recorded(tag)
        for r in rows:
            truth = source.pop(r["case"])
            if r["group"] != truth["group"] or set(r["views"]) != set(truth["views"]):
                raise ValueError("Changed external subjects")
            for name, values in r["views"].items():
                if set(values) != set(truth["views"][name]):
                    raise ValueError("Incomplete external source")
                for v in values.values():
                    if v["domain"] != d or [b - a for a, b in p.ranges(v["units"])] != [
                        n for n, _ in v["parts"]
                    ]:
                        raise ValueError("Incorrect external domain or windows")
        if source:
            raise ValueError("Missing external cases")
        scores = []
        for name in ("native", "equal"):
            for k in cases.MODELS:
                part = [r for r in rows if k in r["views"].get(name, {})]
                if not part:
                    raise ValueError("Missing generator")
                stats, _ = evaluate(part, name, k, cfg, draws)
                scores.append(dict(view=name, source=k, missing=len(rows) - len(part), **stats))
        print(tag, len(rows), flush=True)
        results[tag] = dict(domain=d, scores=scores)
    save_json(p.OUTPUT / "archives.json", results)


def main(draws=DRAWS):
    aggregate = defaultdict(list)
    for d in sorted(TEXT_DOMAINS):
        table = domain(d, draws)
        print(d, {"/".join(k): round(v[0]["auc"], 4) for k, v in table.items()}, flush=True)
        for key, v in table.items():
            aggregate[key].append(v)
    output = []
    for (view, source), records in sorted(aggregate.items()):
        band = {
            k: metrics.interval(np.mean([v[k] for r, v in records], axis=0))
            for k in SCORES
            if all(k in v for r, v in records)
        }
        output.append(
            dict(
                view=view,
                source=source,
                domains=len(records),
                n=sum(r["n"] for r, v in records),
                interval=band,
                **{k: mean(r[k] for r, v in records) for k in SCORES},
            )
        )
    save_json(p.OUTPUT / "summary.json", dict(draws=draws, macro=output))
    archives(draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("calibrate", "summary"))
    parser.add_argument("--draws", default=DRAWS, type=int)
    a = parser.parse_args()
    if a.step == "calibrate":
        calibrate()
    else:
        main(a.draws)
