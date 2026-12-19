"""Fit calibration on its own partition and assess every held-out source, including abstentions."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import (
    ARTIFACTS,
    CORE,
    DOMAINS,
    RESULTS,
    load_json,
    matrix,
    save_json,
    schema,
)
from .decision import decide, gates, sample_flags, test_flags
from .evidence import EMPTY, score, table, target
from .metrics import (
    calibrate,
    calibration_bins,
    grouped_metrics,
    interval,
    performance,
    probability,
    roc,
    thresholds,
)
from .predictions import additional, index, replay

ENGINES = ("constant", "scale", "reference", "lora")
CAL = ARTIFACTS / "calibration"


def slices(pairs, s, extras):
    """Map every subset to its material, not merely a count of alternative outputs."""
    out = defaultdict(list)
    totals = Counter(r["split"] for r in pairs)
    for r in pairs:
        group, split = r["group"], r["split"]
        h, a = map(tuple, r["x"])
        base = [(group, 0, h), (group, 1, a)]
        out[split, "main", "all"].extend(base)
        if split in {"dev", "cal"}:
            continue
        for col in ("model", "lang", "source"):
            out[split, col, r[col]].extend(base)
        for key, other in r.get("other", {}).items():
            out[split, "other", key].extend([(group, 0, h), (group, 1, tuple(other))])
        for key, (x, y) in r.get("stress", {}).items():
            out[split, "stress", key].extend([(group, 0, tuple(x)), (group, 1, tuple(y))])
        audit = r.get("audit", {})
        if "units" in s["columns"]:
            j = s["columns"].index("units")
            if min(h[j], a[j]) >= 0.8 * max(1, h[j], a[j]):
                out[split, "subset", "similar_length"].extend(base)
        if "ai_seen" in audit and not (audit.get("ai_seen") or audit.get("human_seen")):
            out[split, "subset", "unseen"].extend(base)
        if ("clipped" in audit or "ai_clipped" in audit) and not (
            audit.get("clipped") or audit.get("ai_clipped")
        ):
            out[split, "subset", "unclipped"].extend(base)
        if "self_mark" in s["columns"]:
            j = s["columns"].index("self_mark")
            if not h[j] and not a[j]:
                out[split, "subset", "no_self_report"].extend(base)
        if "status" in audit and audit["status"]["human"] == audit["status"]["ai"] == "pass":
            out[split, "subset", "both_pass"].extend(base)
    for key in list(out):
        split, kind, _ = key
        if kind in {"model", "source", "lang", "subset"} and len(out[key]) == 2 * totals[split]:
            del out[key]
    for r in extras:
        row = (r["group"], r["y"], tuple(r["x"]))
        if s["domain"] == "speech":
            out["auxiliary", "original_mixture", "all"].append(row)
        out[
            "auxiliary", "collection", r["source"] if s["domain"] == "slide-aesthetics" else r["model"]
        ].append(row)
    return out


def signals(data, engine, ref_model, cache):
    x = [k for _, _, k in data]
    y = np.array([v for _, v, _ in data], int)
    if engine == "constant":
        z = np.zeros(len(y))
    elif engine == "lora":
        z = np.array([cache[t]["margin"] for t in x], dtype=float)
    else:
        z = np.array([score(ref_model[engine], t) for t in x], float)
    return y, z


def calibration(engine, data, ref_model, cache, s):
    dev, dev_logits = signals(data["dev", "main", "all"], engine, ref_model, cache)
    y, z = signals(data["cal", "main", "all"], engine, ref_model, cache)
    cal = calibrate(y, z)
    p = probability(cal, z)
    cal.update(thresholds(y, p))
    cal["dev_auc"] = roc(dev, dev_logits)
    cal["blockers"] = gates(cal["dev_auc"], s, cal)
    cal["calibration_fpr"] = float((p[y == 0] > cal["high"]).mean())
    cal["calibration_tpr"] = float((p[y == 1] > cal["high"]).mean())
    return cal


def coverage(result, y, p, cal, flags):
    decisions = [decide(cal, prob, prob, f)[0] for prob, f in zip(p, flags)]
    accepted = np.array([v != "uncertain" for v in decisions])
    predicted = np.array([v == "model" for v in decisions])
    result.update(
        accepted=int(accepted.sum()),
        coverage=float(accepted.mean()),
        errors=int(((predicted != y) & accepted).sum()),
        selective_error=float((predicted[accepted] != y[accepted]).mean()) if accepted.any() else None,
        issued_fpr=float(predicted[y == 0].mean()) if (y == 0).any() else None,
        issued_tpr=float(predicted[y == 1].mean()) if (y == 1).any() else None,
    )


def grounding(ref, rows, cache):
    acc = []
    for _, _, x in rows:
        result = cache[x]
        theory = target(table(ref, x))
        desired = set(theory) - {EMPTY}
        got = set(result["codes"]) - {EMPTY}
        acc.append(
            [
                result["valid"] / 5,
                theory == result["codes"],
                len(desired & got) / len(desired) if desired else 1.0,
                bool(desired),
            ]
        )
    return dict(
        zip(("grammar", "evidence_exact", "evidence_recall", "any_cue"), map(float, np.mean(acc, axis=0)))
    )


def study(d, engines, draws, outdir):
    s = schema(d)
    pairs = matrix(d, ["dev", "cal", "test", "external"])
    extra = additional(d)
    refs = load_json(ARTIFACTS / "reference" / f"{d}.json")
    if refs["sha256"] != s["sha256"]:
        raise ValueError(f"Rebuild reference for {d}")
    cache = {}
    if "lora" in engines:
        stored = replay(d)
        cache = {x: stored[k] for x, k in index(d, pairs, extra).items()}
        if len(stored) != len(cache):
            raise ValueError("Inconsistent evaluation snapshots")
    data = slices(pairs, s, extra)
    cals = {e: calibration(e, data, refs, cache, s) for e in engines}
    cals["languages"] = dict(Counter(r["lang"] for r in matrix(d, ["train"])))
    cals["sha256"] = s["sha256"]
    save_json((CAL if outdir == RESULTS else outdir / "calibration") / f"{d}.json", cals)
    output = []
    samples = {}
    for (split, kind, name), rows in data.items():
        if split in {"cal", "dev"}:
            continue
        main = kind == "main"
        detailed = main or kind in {"stress", "other", "original_mixture", "collection"}
        if main:
            flags = [
                test_flags(r, i, s, refs["reference"], cals["languages"])
                for r in pairs
                if r["split"] == split
                for i in (0, 1)
            ]
        else:
            flags = [sample_flags(x, s, refs["reference"]) for _, _, x in rows]
        for engine in engines:
            if not main and engine in {"scale", "constant"}:
                continue
            y, z = signals(rows, engine, refs, cache)
            conf = cals[engine]
            p = probability(conf, z)
            groups = [g for g, _, _ in rows]
            if detailed:
                amount = draws if main else min(500, draws)
                metrics, dist = grouped_metrics(y, p, groups, conf, amount)
            else:
                metrics = performance(y, p, conf)
                metrics["groups"] = len(set(groups))
            if engine in {"lora", "reference"}:
                coverage(metrics, y, p, conf, flags)
            metrics["raw_auc"] = roc(y, z)
            if main:
                metrics["calibration_curve"] = calibration_bins(y, p)
                if engine == "lora":
                    metrics.update(grounding(refs["reference"], rows, cache))
                if split == "test":
                    samples[engine] = dist
            output.append(dict(domain=d, engine=engine, split=split, kind=kind, name=name, **metrics))
    print(
        d,
        {r["engine"]: round(r["auc"], 4) for r in output if r["split"] == "test" and r["kind"] == "main"},
        flush=True,
    )
    save_json(outdir / "domains" / f"{d}.json", output)
    return output, samples


def macro(rows, distributions, engines, domains):
    results = {}
    aggregate = {}
    for e in engines:
        overall = [
            r
            for r in rows
            if r["domain"] in domains and r["split"] == "test" and r["engine"] == e and r["kind"] == "main"
        ]
        keys = (
            "auc",
            "brier",
            "fpr",
            "tpr",
            "ece",
            "raw_auc",
            "coverage",
            "issued_fpr",
            "issued_tpr",
            "grammar",
            "evidence_exact",
            "evidence_recall",
        )
        values = {k: float(np.mean([r[k] for r in overall])) for k in keys if all(k in r for r in overall)}
        fields = {}
        for k in ("auc", "brier", "fpr", "tpr"):
            dist = [distributions[d][e].get(k) for d in domains]
            if all(x is not None for x in dist):
                sample = np.mean(dist, axis=0)
                fields[k] = interval(sample)
                aggregate[e, k] = sample
        if "accepted" in overall[0]:
            values["accepted"] = sum(r["accepted"] for r in overall)
            n = values["accepted"]
            values["pooled_selective_error"] = sum(r["errors"] for r in overall) / n if n else None
        results[e] = {**values, "interval": fields}
    for base in ("reference", "scale"):
        if "lora" in results:
            diffs = {}
            for key in ("auc", "brier", "fpr", "tpr"):
                diffs[key] = {"diff": results["lora"][key] - results[base][key]}
                if ("lora", key) in aggregate and (base, key) in aggregate:
                    diffs[key]["interval"] = interval(aggregate["lora", key] - aggregate[base, key])
            results["lora_minus_" + base] = diffs
    return results


def export(path, rows):
    fields = [
        "domain",
        "engine",
        "split",
        "kind",
        "name",
        "real",
        "synthetic",
        "groups",
        "auc",
        "auc_l",
        "auc_u",
        "brier",
        "ece",
        "fpr",
        "fpr_l",
        "fpr_u",
        "tpr",
        "tpr_l",
        "tpr_u",
        "fpr50",
        "tpr50",
        "raw_auc",
        "mean_human",
        "mean_model",
        "coverage",
        "issued_fpr",
        "issued_tpr",
        "selective_error",
        "evidence_exact",
        "evidence_recall",
        "grammar",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            flat = {k: r.get(k) for k in fields}
            for k in ("auc", "fpr", "tpr"):
                if (bounds := r.get("interval", {}).get(k)) is not None:
                    flat[k + "_l"], flat[k + "_u"] = bounds
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in flat.items()})


def main(domains, engines, draws, outdir):
    rows = []
    distributions = {}
    for d in domains:
        current, dist = study(d, engines, draws, outdir)
        distributions[d] = dist
        rows.extend(current)
    selected = [d for d in domains if d in CORE]
    if selected:
        save_json(
            outdir / "macro.json",
            dict(domains=selected, draws=draws, results=macro(rows, distributions, engines, selected)),
        )
    export(outdir / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", nargs="*")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--outdir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.outdir == RESULTS and (args.domains or args.reference_only):
        parser.error("Partial runs require a separate --outdir")
    with threadpool_limits(1):
        main(
            args.domains or DOMAINS, ENGINES[:-1] if args.reference_only else ENGINES, args.draws, args.outdir
        )
