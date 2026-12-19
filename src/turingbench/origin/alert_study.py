"""Predictive values under five prevalence scenarios, with group-sampled exact count bounds."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

from .catalog import RESULTS, save_json
from .common import uid

PRIORS = (1, 5, 10, 20, 50)
OUTPUT = RESULTS / "text-transfer" / "alerts.json"
LABELS = ("model", "human")


@lru_cache(maxsize=4000)
def bounds(x, n, multiplicity):
    """Equal-tailed binomial bounds with a per-archive Bonferroni family."""
    from scipy.special import betaincinv

    if not (0 <= x <= n and n > 0 and multiplicity >= 1):
        raise ValueError("Expected a valid cluster count and multiplicity")
    tail = 0.025 / multiplicity
    return [
        0.0 if x == 0 else float(betaincinv(x, n - x + 1, tail)),
        1.0 if x == n else float(betaincinv(x + 1, n - x, 1 - tail)),
    ]


def pick(name, cases):
    """Pick one prompt per cluster, without reading scores or model identity."""
    groups = defaultdict(list)
    for case, group in cases.items():
        groups[group].append(case)
    return [min(groups[g], key=lambda c: (uid("alert-group-v1", name, c), c)) for g in sorted(groups)]


def stream(name):
    from . import short_inputs, short_study, transfer_review
    from .challenge_files import MODELS
    from .text_transfer import ARCHIVES

    d = transfer_review.SETTINGS[name]
    data = short_inputs.inputs(name, transfer_review.CACHE, transfer_review.metadata(name))
    split = "external" if name in ARCHIVES else "test"
    sides = ("human", *(() if name in ARCHIVES else ("ai",)), *MODELS)
    cases = {}
    scores = {}
    skipped = Counter()
    seen = set()
    for r, _, _ in transfer_review.archives(name):
        if r["split"] != split:
            continue
        c = r["case"]
        if c in seen:
            raise ValueError("Repeated prompt")
        seen.add(c)
        native = set(r["views"]["native"])
        if not native <= set(sides):
            raise ValueError("Unknown source")
        if native != set(sides):
            skipped.update(set(sides) - native)
            continue
        cases[c] = r["group"]
        readings = {}
        for m in sides:
            item = data[c, m]["native"]
            readings[m] = {
                prior: short_study.evaluate("review", d, item, prior=prior / 100)[2] for prior in PRIORS
            }
        scores[c] = readings
    if not cases:
        raise ValueError("No common prompts")
    size = dict(
        tasks=len(seen),
        common=len(cases),
        excluded=len(seen) - len(cases),
        missing=dict(skipped),
        groups=len(set(cases.values())),
    )
    return dict(domain=d, split=split, sides=sides, **size), cases, scores


def count(cases, scores, sides, independent):
    n = len(cases)
    if not n or len(set(cases)) != n or len(set(sides)) != len(sides):
        raise ValueError("Choose unique cases and sources")
    tests = len(PRIORS) * len(sides) * len(LABELS) if independent else None
    result = {}
    for m in sides:
        hist = {}
        for prior in PRIORS:
            labels = Counter(scores[c][m][prior] for c in cases)
            if not labels.keys() <= {*LABELS, "uncertain"}:
                raise ValueError("Unknown decision")
            hist[prior] = {
                name: dict(
                    n=labels[name],
                    rate=labels[name] / n,
                    interval=bounds(labels[name], n, tests) if tests else None,
                )
                for name in LABELS
            }
        result[m] = hist
    return dict(n=n, simultaneous_rates=tests, triggers=result)


def precision(a, b, prevalence):
    good, bad = a * prevalence, b * (1 - prevalence)
    return good / (good + bad) if good + bad else None


def alert(positive, negative, prevalence):
    if not 0 < prevalence < 1:
        raise ValueError("Prevalence must be in (0,1)")
    a, b = positive["rate"], negative["rate"]
    est = precision(a, b, prevalence)
    interval = None
    if est is not None and positive["interval"] is not None:
        l, h = positive["interval"]
        x, y = negative["interval"]
        interval = [precision(l, y, prevalence), precision(h, x, prevalence)]
    return dict(
        correct_per_1000=1000 * prevalence * a,
        false_per_1000=1000 * (1 - prevalence) * b,
        precision=est,
        interval=interval,
    )


def scenarios(tally):
    out = []
    h = tally["triggers"]["human"]
    for source, model in tally["triggers"].items():
        if source == "human":
            continue
        for percent in PRIORS:
            p = percent / 100
            for setting in sorted({percent, 50}):
                a, b = model[setting], h[setting]
                suspect = alert(a["model"], b["model"], p)
                historical = alert(b["human"], a["human"], 1 - p)
                issued = sum(q["correct_per_1000"] + q["false_per_1000"] for q in (suspect, historical))
                if issued > 1000 + 1e-8:
                    raise ValueError("Too many decisions")
                out.append(
                    dict(
                        source=source,
                        prevalence=percent,
                        setting=setting,
                        model=suspect,
                        human=historical,
                        uncertain_per_1000=max(0.0, 1000 - issued),
                    )
                )
    return out


def study(name):
    meta, cases, scores = stream(name)
    balanced = pick(name, cases)
    if len(balanced) != meta["groups"]:
        raise ValueError("Group count changed")
    selection = {}
    for key, keys in [("one", balanced), ("all", sorted(cases))]:
        tally = count(keys, scores, meta["sides"], key == "one")
        selection[key] = dict(tally, scenarios=scenarios(tally))
    return dict(**meta, **selection)


def main():
    from .transfer_review import SETTINGS

    report = {}
    for name in sorted(SETTINGS):
        s = study(name)
        print(name, s["common"], s["groups"], "excluded", s["excluded"], flush=True)
        report[name] = s
    save_json(OUTPUT, report)


if __name__ == "__main__":
    main()
