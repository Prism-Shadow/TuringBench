"""Independently calibrate and assess the raw reader, including per-fragment verification."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import segments
from .benchmark import coverage, export
from .catalog import ARTIFACTS, RESULTS, STUDIES, load_json, matrix, save_json, schema
from .classify import artifacts, input_flags
from .decision import gates
from .direct_eval import replay
from .evidence import calibrated
from .metrics import (
    calibrate,
    calibration_bins,
    grouped_metrics,
    interval,
    performance,
    roc,
    thresholds,
)
from .writing import TEXT_DOMAINS


def controls(records, d, s):
    scores = {}
    for split in ("dev", "cal"):
        y = np.tile([0, 1], len(records[split, "main", "all"]) // 2)
        z = [r["margin"] for _, _, r, _ in records[split, "main", "all"]]
        if split == "dev":
            scores["dev_auc"] = roc(y, z)
            continue
        scores.update(calibrate(y, z))
        p = np.array([calibrated(v, scores) for v in z])
        scores.update(thresholds(y, p))
        scores["calibration_fpr"] = float((p[y == 0] > scores["high"]).mean())
        scores["calibration_tpr"] = float((p[y == 1] > scores["high"]).mean())
    scores["blockers"] = gates(scores["dev_auc"], s, scores)
    save_json(ARTIFACTS / "direct-calibration" / f"{d}.json", dict(sha256=s["sha256"], direct=scores))
    return scores


def groups(d):
    lookup = replay(d)
    out = defaultdict(list)
    for r in matrix(d, ["dev", "cal", "test", "external"]):
        item = lookup.pop(r["case"])
        g, s = r["group"], r["split"]
        base = [(g, y, q, x) for y, (q, x) in enumerate(zip(item["x"], r["x"], strict=True))]
        out[s, "main", "all"].extend(base)
        if s not in ("test", "external"):
            continue
        for name in ["lang", "model", "source"]:
            out[s, name, r[name]].extend(base)
        if r.get("audit", {}).get("ai_clipped") is False:
            out[s, "subset", "unclipped"].extend(base)
        j = schema(d)["columns"].index("units")
        h, a = [x[j] for x in r["x"]]
        if min(h, a) >= 0.8 * max(h, a, 1):
            out[s, "subset", "similar_length"].extend(base)
        for name, v in item.get("other", {}).items():
            out[s, "other", name].extend([base[0], (g, 1, v, None)])
        for name, vec in item.get("stress", {}).items():
            out[s, "stress", name].extend([(g, y, q, None) for y, q in enumerate(vec)])
    if d == "fiction":
        for case, r in lookup.items():
            if r.get("study") != "hanna" or len(r["other"]) != 10:
                raise ValueError("Bad story benchmark")
            for k, v in r["other"].items():
                out["auxiliary", "hanna", k].extend([(case, 0, r["x"][0], None), (case, 1, v, None)])
    elif lookup:
        raise ValueError("Unexpected records")
    return out


def decisions(d, records, metrics, labels, probs, cal):
    s, ref, base, _ = artifacts(d)
    flags = []
    counts = Counter()
    changes = []
    clipped = 0
    for (_, _, r, x), p in zip(records, probs, strict=True):
        az = segments.checks(r["codes"], r["margin"], r["removed"])
        if len(az["deltas"]) != (r["parts"] if r["parts"] > 1 else 0):
            raise ValueError("Missing deletion")
        f = input_flags(x, s, ref, base, lang=r["lang"])
        f.extend(segments.support_flags(az, p))
        flags.append(f)
        changes.extend(map(abs, az["deltas"]))
        counts.update({k: v for k, v in az.items() if k != "deltas"})
        clipped += int(r["clipped"])
    coverage(metrics, labels, probs, cal, flags)
    metrics["verification"] = dict(
        counts=dict(counts),
        deletions=len(changes),
        clipped=clipped,
        median_abs_delta=float(np.median(changes)) if changes else None,
        sign_agreement=counts["confirmed"] / counts["proposed"] if counts["proposed"] else None,
        strongest_recall=counts["selected_strongest"] / counts["strongest"] if counts["strongest"] else None,
        rejection_flags=dict(Counter(k for f in flags for k in f)),
    )


def study(d):
    rows = groups(d)
    cal = controls(rows, d, schema(d))
    output = []
    distributions = {}
    for (split, kind, name), items in sorted(rows.items()):
        if split in ("cal", "dev"):
            continue
        if kind in ("lang", "model", "source", "subset") and len(items) == len(rows[split, "main", "all"]):
            continue
        who, y, obs, _ = zip(*items)
        margin = np.array([r["margin"] for r in obs])
        y = np.asarray(y)
        prob = np.array([calibrated(v, cal) for v in margin])
        if kind == "main":
            m, dist = grouped_metrics(y, prob, who, cal, 1000)
            m["calibration_curve"] = calibration_bins(y, prob)
            if split == "test":
                distributions = dist
                decisions(d, items, m, y, prob, cal)
        elif kind in ("hanna", "other", "stress"):
            m, _ = grouped_metrics(y, prob, who, cal, 500)
        else:
            m = performance(y, prob, cal)
            m["groups"] = len(set(who))
        m["raw_auc"] = roc(y, margin)
        m["grammar"] = float(np.mean([q["valid"] / 5 for q in obs]))
        output.append(dict(domain=d, split=split, engine="direct", kind=kind, name=name, **m))
    main = next(r for r in output if r["split"] == "test" and r["kind"] == "main")
    print(
        d,
        "auc",
        round(main["auc"], 4),
        "coverage",
        round(main["coverage"], 4),
        "verified",
        main["verification"]["sign_agreement"],
        flush=True,
    )
    save_json(RESULTS / "direct" / f"{d}.json", output)
    return output, distributions


def averages(rows, dist, domains):
    metrics = {}
    for engine in ("direct", "lora", "reference", "scale"):
        selected = [
            r
            for r in rows
            if r["domain"] in domains
            and r["kind"] == "main"
            and r["split"] == "test"
            and r["engine"] == engine
        ]
        if {r["domain"] for r in selected} != set(domains) or len(selected) != len(domains):
            raise ValueError("Incomplete macro-average")
        keys = ["auc", "brier", "ece", "fpr", "tpr", "coverage", "issued_fpr", "issued_tpr"]
        metrics[engine] = {
            k: float(np.mean([r[k] for r in selected])) for k in keys if all(k in r for r in selected)
        }
        if engine == "direct":
            metrics[engine]["interval"] = {
                k: interval(np.mean([dist[d][k] for d in domains], axis=0))
                for k in ("auc", "brier", "fpr", "tpr")
            }
            checks = Counter()
            for r in selected:
                checks.update(r["verification"]["counts"])
            metrics[engine]["fragment_counts"] = dict(checks)
            metrics[engine]["deletions"] = sum(r["verification"]["deletions"] for r in selected)
    return metrics


def main():
    rows = []
    dist = {}
    for d in sorted(TEXT_DOMAINS):
        subset, dist[d] = study(d)
        rows.extend(subset)
        rows.extend(load_json(RESULTS / "domains" / f"{d}.json"))
    export(RESULTS / "direct-scores.csv", [r for r in rows if r["engine"] == "direct"])
    save_json(
        RESULTS / "direct-macro.json",
        dict(core=averages(rows, dist, STUDIES["text"]), extended=averages(rows, dist, sorted(TEXT_DOMAINS))),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
