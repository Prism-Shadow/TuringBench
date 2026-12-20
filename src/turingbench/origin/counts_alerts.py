"""How far can one observed false-alarm count support an alert on a 36-domain panel?"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from . import alert_study as method
from . import counts as c
from . import counts_infer as run
from . import counts_reader as reader
from .catalog import RESULTS, load_json, save_json, sha256
from .common import uid
from .counts_devices import GROUPS

OUTPUT = RESULTS / "counts" / "alerts.json"
SOURCES = ("human", "ai")
MULTIPLICITY = len(method.PRIORS) * len(method.LABELS) * len(SOURCES)
TOTAL = MULTIPLICITY * len(c.NAMES)
PERCENT = (50, 80, 90)


def evaluate(keys, records):
    local = method.count(keys, records, SOURCES, True)
    if local["simultaneous_rates"] != MULTIPLICITY:
        raise ValueError("Unexpected alert family")
    joint = deepcopy(local)
    joint["simultaneous_rates"] = TOTAL
    for table in joint["triggers"].values():
        for flags in table.values():
            for rate in flags.values():
                rate["interval"] = method.bounds(rate["n"], len(keys), TOTAL)
    choices = compare_intervals(local, joint)
    return dict(
        groups=len(keys),
        scenarios=choices,
        selection=uid("counts-alert", sorted(keys)),
        triggers=local["triggers"],
        joint=joint["triggers"],
    )


def compare_intervals(local, joint):
    choices = method.scenarios(local)
    for loc, all_domains in zip(choices, method.scenarios(joint), strict=True):
        y = loc["setting"]
        for side in method.LABELS:
            response = loc[side]
            if response["precision"] != all_domains[side]["precision"]:
                raise ValueError("Mismatched experiment")
            response["joint"] = all_domains[side]["interval"]
            correct, wrong = SOURCES if side == "human" else SOURCES[::-1]
            for source, name in ((correct, "true"), (wrong, "false")):
                response[name] = local["triggers"][source][y][side]["n"]
            if response["precision"] is not None:
                a, b = response["interval"]
                l, h = response["joint"]
                if not (l <= a <= response["precision"] <= b <= h):
                    raise ValueError("Precision limits disagree")
    return choices


def one(d):
    _, bundle, study = reader.resources(d)
    params = bundle["parameters"]["chinese"]
    source = study["test"]
    groups = {}
    outputs = {}
    for row, cells, group, _ in run.checked(d):
        if row["split"] != "test" or row["tag"] not in run.DIRECT:
            continue
        name = row["case"]
        side = SOURCES[run.DIRECT.index(row["tag"])]
        if groups.setdefault(name, group) != group or side in outputs.setdefault(name, {}):
            raise ValueError("Duplicated response or mismatched groups")
        observation = reader.observed(cells, row["output"])["chinese"]
        outputs[name][side] = {
            v: reader.decide(observation, params, v / 100)["direction"] for v in method.PRIORS
        }
    keys = method.pick("counts/" + d, groups)
    if (
        len(groups) != source["pairs"]
        or len(keys) != source["groups"]
        or any(set(x) != set(SOURCES) for x in outputs.values())
    ):
        raise ValueError("Changed test universe")
    for p in (1, 10, 50):
        spec = source["priors"][str(p / 100)]["counts"]
        for k, side in zip(SOURCES, ("human", "model"), strict=True):
            if Counter(z[k][p] for z in outputs.values()) != Counter(spec[side]):
                raise ValueError("Changed full-sample decisions")
    report = evaluate(keys, outputs)
    return dict(test=len(outputs), **report)


def summary(domains):
    out = []
    for settings in zip(*(v["scenarios"] for v in domains), strict=True):
        keys = {(r["prevalence"], r["setting"]) for r in settings}
        if len(keys) != 1:
            raise ValueError("Different prevalence grid")
        prevalence, setting = keys.pop()
        record = dict(prevalence=prevalence, setting=setting)
        for side in method.LABELS:
            available = [r[side] for r in settings if r[side]["precision"] is not None]
            flags = dict(available=len(available), no_false=sum(r["false"] == 0 for r in available))
            for criterion in ("interval", "joint"):
                flags[criterion] = {
                    str(v): sum(m[criterion][0] >= v / 100 for m in available) for v in PERCENT
                }
            record[side] = flags
        out.append(record)
    return out


def display(domain, prior, label):
    """Report the measured alert stream at this exact prior. Do not interpolate a threshold."""
    if label not in method.LABELS or prior not in {v / 100 for v in method.PRIORS}:
        return None
    x = load_json(OUTPUT)
    if sha256(c.SUMMARY) != x["summary"]:
        raise ValueError("Changed count-reader study")
    return describe(x["domains"][domain], prior, label)


def describe(domain, prior, label):
    data = next(
        z[label] for z in domain["scenarios"] if z["prevalence"] == z["setting"] == round(100 * prior)
    )
    n = domain["groups"]
    p = data["precision"]
    if p is None:
        note = f"同领域每组抽一题，共 {n:,} 组，未观察到这个方向的提示，无法估计此类提示的正确比例。"
    else:
        a, b = data["interval"]
        note = (
            f"同领域每组抽一题。两类各有 {n:,} 份，这一方向报对 {data['true']:,} 份、误报 {data['false']:,} 份。"
            f"若模型稿占比为 {prior:.0%}，估计同向提示中有 {p:.1%} 来源相符，域内保守区间为 {a:.1%} 至 {b:.1%}。"
            "区间假设组间独立且分布不变，不能当作这件材料的概率区间。"
        )
    return dict(**data, groups=n, prior=prior, side=label, note=note)


def verify():
    """Rebuild all saved scenarios from class denominators, without numerical dependencies."""
    study = load_json(c.SUMMARY)["domains"]
    archive = load_json(OUTPUT)
    rows = archive["domains"]
    if (
        set(rows) != set(c.NAMES)
        or archive["summary"] != sha256(c.SUMMARY)
        or archive["rates"] != MULTIPLICITY
        or archive["total_rates"] != TOTAL
    ):
        raise ValueError("Unrecognized alert study")
    for d, r in rows.items():
        target = study[d]["test"]
        n = r["groups"]
        if not 0 < n == target["groups"] <= r["test"] == target["pairs"]:
            raise ValueError("Wrong group size")
        tables = []
        for name in ("triggers", "joint"):
            original = r[name]
            if set(original) != set(SOURCES):
                raise ValueError("Missing true source")
            t = {k: {int(p): x for p, x in z.items()} for k, z in original.items()}
            for grid in t.values():
                if set(grid) != set(method.PRIORS) or len(grid) != len(method.PRIORS):
                    raise ValueError("Unexpected prior")
                for rates in grid.values():
                    if set(rates) != set(method.LABELS) or sum(v["n"] for v in rates.values()) > n:
                        raise ValueError("Invalid issued count")
                    for v in rates.values():
                        a, b = v["interval"]
                        if type(v["n"]) is not int or not 0 <= a <= v["rate"] == v["n"] / n <= b <= 1:
                            raise ValueError("Invalid interval or rate")
            tables.append(dict(triggers=t))
        for side in SOURCES:
            for p in method.PRIORS:
                for direction in method.LABELS:
                    x, y = [item["triggers"][side][p][direction] for item in tables]
                    l, h = x["interval"]
                    a, b = y["interval"]
                    if y["n"] != x["n"] or not a <= l <= h <= b:
                        raise ValueError("Non-nested count intervals")
        if r["scenarios"] != compare_intervals(*tables):
            raise ValueError("Incorrect predictive value")
    if archive["panels"] != {k: summary([rows[d] for d in ids]) for k, ids in GROUPS.items()}:
        raise ValueError("Changed alert totals")


def main():
    results = {}
    for d in c.NAMES:
        results[d] = one(d)
        print(d, results[d]["test"], results[d]["groups"], flush=True)
    panels = {k: summary([results[d] for d in ids]) for k, ids in GROUPS.items()}
    save_json(
        OUTPUT,
        dict(
            domains=results, panels=panels, rates=MULTIPLICITY, total_rates=TOTAL, summary=sha256(c.SUMMARY)
        ),
    )


if __name__ == "__main__":
    main()
