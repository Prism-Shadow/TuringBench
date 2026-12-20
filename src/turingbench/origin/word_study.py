"""How often do local phrase checks survive a control and agree with whole-fragment removal?"""

from __future__ import annotations

import numpy as np

from . import challenge_eval, direct_eval, segments, short_inputs
from . import word_checks as wc
from . import word_inputs as src
from .catalog import load_json, save_json, sha256
from .common import read, uid
from .evidence import CUES
from .metrics import weights

DEST = src.CACHE / "summary.json"
DRAWS = 1000
PAPER = (
    "eligible",
    "two_directions",
    "highlight",
    "both_highlight",
    "suggested",
    "passed",
    "both_passed",
    "none_passed",
    "model_pass",
    "human_pass",
)
TERMS = (
    "highlight",
    "passed",
    "suggested",
    "target",
    "higher_than_control",
    "whole_segment",
    "replay",
    "control_alone",
    "fail_control",
    "opposite_target",
    "opposite_control",
    "suggested_and_passed",
    "controls_agree",
    "drift_over_threshold",
)
AVERAGES = ("target_change", "comparison", "segment_change", "abs_drift")


def check_values(meta, old, probe, prior=None):
    sign = wc.DIRECTIONS[meta["direction"]]
    key = meta["fragment"]
    values = probe["removed"]
    base = probe["margin"]
    cutoff = segments.MIN_CHANGE
    result = wc.assessment(sign, old["margin"], base, values, prior)
    effect = result["changes"]
    supported = (key, sign) in segments.signed(old["codes"])
    ok = result["passed"]
    alternative = sign * (base - values[1])
    return dict(
        passed=ok,
        highlight=result["highlight"],
        suggested=supported,
        target=effect["target"] >= cutoff,
        higher_than_control=effect["control"] >= cutoff,
        whole_segment=effect["fragment"] >= cutoff,
        replay=effect["replay"] >= cutoff,
        control_alone=alternative >= cutoff,
        fail_control=effect["target"] >= cutoff and effect["control"] < cutoff,
        opposite_target=effect["target"] <= -cutoff,
        opposite_control=effect["control"] <= -cutoff,
        suggested_and_passed=supported and ok,
        controls_agree=effect["target"] >= cutoff and effect["control"] >= cutoff,
        drift_over_threshold=abs(result["repeated_difference"]) >= cutoff,
        abs_drift=abs(result["repeated_difference"]),
        target_change=effect["target"],
        comparison=effect["control"],
        segment_change=effect["fragment"],
    )


def material(d):
    baseline = direct_eval.replay(d)
    path = challenge_eval.CACHE / f"{d}-direct.jsonl.gz"
    info = load_json(path.with_suffix(".json"))
    if info["deps"] != challenge_eval.data_id(d, "direct") or sha256(path) != info["sha256"]:
        raise ValueError("Stale original score")
    extra = {tuple(r["key"]): r for r in read(path)}
    probes = short_inputs.inputs(d, src.CACHE, src.signature(d))
    for rec in src.select(d):
        case = rec["case"]
        for who in src.SIDES:
            x = rec["x"][who]
            known = (
                baseline[case]["x"][src.SIDES.index(who)] if who in src.SIDES[:2] else extra[case, "x", who]
            )
            references = wc.frequencies(d, *wc.conditions(d, x))
            choices = probes.pop((case, who))
            prior = None
            items = []
            for side, v in choices.items():
                meta = v["meta"]
                k = meta["category"]
                if (
                    k not in references
                    or meta["direction"] != side
                    or references[k]["direction"] != side
                    or meta["units"] not in range(1, 5)
                    or meta["script"] not in ("han", "latin")
                    or meta["char_gap"] < 0
                    or meta["boundary_mismatches"] not in range(3)
                    or len(v["removed"]) != 3
                ):
                    raise ValueError("Invalid candidate category, direction or perturbations")
                if who in src.SIDES[:2]:
                    prior = known["removed"][CUES.index(meta["fragment"])]
                metrics = check_values(meta, known, v, prior)
                items.append(dict(**metrics, **meta, clipped=v["clipped"], group=rec["group"]))
            surviving = {x["direction"] for x in items if x["passed"]}
            yield dict(
                group=rec["group"],
                source=who,
                domain=d,
                probes=items,
                eligible=bool(items),
                highlight=any(x["highlight"] for x in items),
                both_highlight=len(items) == 2 and all(x["highlight"] for x in items),
                two_directions=len(items) == 2,
                passed=bool(surviving),
                suggested=any(x["suggested"] for x in items),
                none_passed=bool(items) and not surviving,
                both_passed=len(surviving) == 2,
                model_pass="model" in surviving,
                human_pass="human" in surviving,
            )
    if probes:
        raise ValueError("Unmatched scored material")


def summary_for(items, fields, tag, sig=()):
    if not items:
        return dict(n=0, groups=0)
    groups, index = np.unique([r["group"] for r in items], return_inverse=True)
    n = len(items)
    totals = {k: sum(int(r[k]) for r in items) for k in fields}
    point = dict(n=n, groups=len(groups), counts=totals, rates={k: v / n for k, v in totals.items()})
    if len(groups) >= 2 and sig:
        m = np.zeros((len(groups), len(sig) + 1))
        np.add.at(m, index, [[1] + [r[k] for k in sig] for r in items])
        draws = np.concatenate([w @ m for w in weights(len(groups), DRAWS, tag)])
        probs = draws[:, 1:] / draws[:, 0, None]
        limits = np.quantile(probs, [0.025, 0.975], axis=0).T.tolist()
        point["interval"] = dict(zip(sig, limits, strict=True))
    return point


def terms(probes, name, ci=True):
    keys = (
        ("passed", "highlight", "target", "higher_than_control", "controls_agree", "whole_segment")
        if ci
        else ()
    )
    stats = summary_for(probes, TERMS, name, keys)
    if probes:
        stats["mean"] = {k: float(np.mean([z[k] for z in probes])) for k in AVERAGES}
        stats["median"] = {k: float(np.median([z[k] for z in probes])) for k in AVERAGES}
    return stats


def report(rows, label, extended=False):
    name = uid(wc.TAG, label)
    probes = [v for r in rows for v in r["probes"]]
    out = dict(
        materials=summary_for(rows, PAPER, name, ("eligible", "passed", "both_passed", "highlight")),
        probes=terms(probes, name),
    )
    if extended:
        out.update(
            by_expression={
                k: terms([v for v in probes if v["category"] == k], name, False) for k in wc.LABELS
            },
            direction={
                k: terms([v for v in probes if v["direction"] == k], [name, k]) for k in wc.DIRECTIONS
            },
            by_script={
                k: terms([v for v in probes if v["script"] == k], [name, k]) for k in ("han", "latin")
            },
            tighter=terms([v for v in probes if not v["clipped"] and v["char_gap"] <= 1], [name, "tighter"]),
            suggested=terms([v for v in probes if v["suggested"]], [name, "suggested"]),
            same_boundary=terms([v for v in probes if v["boundary_mismatches"] == 0], [name, "boundary"]),
        )
    return out


def summary():
    rows = []
    public = {}
    for d in src.PANELS:
        panel = list(material(d))
        rows.extend(panel)
        path = src.CACHE / (d + ".jsonl.gz")
        public[d] = dict(
            sha256=sha256(path),
            by_source={k: report([r for r in panel if r["source"] == k], [d, k]) for k in src.SIDES},
        )
        print(d, len(panel), sum(r["eligible"] for r in panel), sum(r["passed"] for r in panel), flush=True)
    # Namespacing protects against accidental reuse of the same group label across different domains.
    for r in rows:
        code = uid(wc.TAG, r["domain"], r["group"])
        r["group"] = code
        for z in r["probes"]:
            z["group"] = code
    totals = {k: report([r for r in rows if r["source"] == k], k, True) for k in src.SIDES}
    save_json(DEST, dict(version=wc.TAG, draws=DRAWS, domains=public, pooled=totals))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        summary()
