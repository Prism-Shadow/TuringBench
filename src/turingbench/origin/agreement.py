"""Concordance of two independently applied decision rules on the same text, with a volume-matched control."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

import numpy as np

from . import (
    passage_external,
    passage_inputs,
    passage_study,
    public_score,
    public_text,
    transfer_review,
)
from . import passages as p
from . import review_metrics as rm
from .catalog import RESULTS, load_json, save_json
from .challenge_files import MODELS
from .joint_text import verdict
from .metrics import interval
from .writing import TEXT_DOMAINS

SUMMARY = RESULTS / "agreement.json"
OPTIONS = ("model", "human", "uncertain")
READERS = ("review", "passages", "both")
SOURCES = ("ai", *MODELS)
DRAWS = 1000


@dataclass(frozen=True)
class Reading:
    group: str
    truth: str
    score: float
    review: str
    passages: str

    def __post_init__(self):
        if not self.group or self.truth not in OPTIONS[:2] or not 0 <= self.score <= 1:
            raise ValueError("Missing source or score")
        if self.review not in OPTIONS or self.passages not in OPTIONS:
            raise ValueError("Invalid verdict")

    @property
    def both(self):
        return verdict(self.review, self.passages)


def same_volume(items, label):
    """Expected errors when ties at a fixed quota are resolved uniformly, without consulting labels."""
    if label not in OPTIONS[:2]:
        raise ValueError("Not a directional verdict")
    available = [v for v in items if v.review == label]
    kept = [v for v in available if v.both == label]
    n = len(kept)
    if not n:
        return dict(
            available=len(available),
            n=0,
            agreement_errors=0,
            score_errors=0.0,
            tied=0,
            fractional=0,
            threshold=None,
        )

    def key(v):
        return v.score if label == "model" else -v.score

    ordered = sorted(available, key=key, reverse=True)
    cut = key(ordered[n - 1])
    above = [r for r in ordered if key(r) > cut]
    tie = [r for r in ordered if key(r) == cut]
    take = n - len(above)
    if not 1 <= take <= len(tie):
        raise ValueError("Unattainable quota")
    errors = sum(r.truth != label for r in above) + sum(r.truth != label for r in tie) * take / len(tie)
    return dict(
        available=len(available),
        n=n,
        agreement_errors=sum(r.truth != label for r in kept),
        score_errors=errors,
        tied=len(tie),
        fractional=take if take < len(tie) else 0,
        threshold=ordered[n - 1].score,
    )


def assess(items, draws=DRAWS):
    if not items:
        raise ValueError("Need observations")
    groups = [v.group for v in items]
    counts = Counter((v.truth, v.review, v.passages) for v in items)
    cells = {k: {x: {y: counts[k, x, y] for y in OPTIONS} for x in OPTIONS} for k in OPTIONS[:2]}
    gold = np.array([int(v.truth == "model") for v in items])
    seen = {r.group for r in items if r.truth == "human"}
    estimates = {}
    samples = {}
    for mode in READERS:
        decisions = [getattr(v, mode) for v in items]
        result, dist = rm.decisions(gold, decisions, groups, draws)
        fp = {v.group for v in items if v.truth == "human" and getattr(v, mode) == "model"}
        result.update(
            human_groups=len(seen),
            groups_affected=len(fp),
            group_fpr=len(fp) / len(seen) if seen else None,
            false_model=sum(v.truth == "human" and getattr(v, mode) == "model" for v in items),
            false_human=sum(v.truth == "model" and getattr(v, mode) == "human" for v in items),
            detections=sum(v.truth == "model" and getattr(v, mode) == "model" for v in items),
        )
        if result["errors"] != result["false_model"] + result["false_human"]:
            raise ValueError("Lost error")
        estimates[mode] = result
        samples[mode] = dist
    for mode in READERS[:2]:
        change = "both_minus_" + mode
        values, dist = rm.compare(
            gold, [r.both for r in items], [getattr(r, mode) for r in items], groups, draws
        )
        estimates[change] = values
        samples[change] = dist
    return dict(
        n=len(items),
        real=len(items) - int(gold.sum()),
        synthetic=int(gold.sum()),
        groups=len(set(groups)),
        cells=cells,
        opposite=sum(v.review != v.passages and "uncertain" not in (v.review, v.passages) for v in items),
        reports=estimates,
        same_volume={k: same_volume(items, k) for k in OPTIONS[:2]},
    ), samples


def readings(tag):
    main = tag in TEXT_DOMAINS
    alias = "held-" + tag if main else tag
    d = transfer_review.SETTINGS[alias]
    cfg, _ = p.configuration(d)
    original = {v["case"]: v for v in passage_inputs.recorded(tag) if not main or v["split"] == "test"}
    options = SOURCES if main else MODELS
    for row in transfer_review.rows(alias):
        if main and row["split"] != "test":
            continue
        info = original.pop(row["case"])
        views = info["views"]
        q = row["scores"]["native"]
        if row["group"] != info["group"] or set(q) != {"human", *options}:
            raise ValueError("Different subjects or missing generators")
        pair = {}
        for name in ("human", *options):
            chosen = "masked" if d == "copywriting" and name == "human" else "native"
            data = views[chosen][name]
            if data["domain"] != d or [n for n, _ in data["parts"]] != [
                b - a for a, b in p.ranges(data["units"])
            ]:
                raise ValueError("Different passage domain or length")
            score, _, label = q[name]["review"]
            verdict = passage_study.review(data, cfg)["decision"]
            pair[name] = Reading(row["group"], "human" if name == "human" else "model", score, label, verdict)
        yield pair
    if original:
        raise ValueError("Missing primary rows")


def news():
    audit = {r["case"]: r for r in passage_external.observed("news")}
    for row in public_score.scored("news"):
        other = audit.pop(row["case"])
        if other["group"] != row["group"] or set(other["items"]) != set(row["items"]):
            raise ValueError("Changed news coverage")
        batch = {}
        for source, views in row["items"].items():
            a, b = views["native"], other["items"][source]
            if a["domain"] != b["domain"] or not math.isclose(a["confidence"], b["route"], abs_tol=1e-9):
                raise ValueError("Different routing for the same material")
            score, _, label, _ = a["results"]["review"]
            batch[source] = Reading(
                row["group"], "human" if source == "human" else "model", score, label, b["report"]["decision"]
            )
        yield batch
    if audit:
        raise ValueError("Missing news cases")


def verify(record, first, second):
    """Cross-check the individually published baselines before counting joint decisions."""
    for reader, expected in (("review", first), ("passages", second)):
        actual = record["reports"][reader]
        for k in ("n", "groups"):
            if record[k] != expected[k]:
                raise ValueError(f"Changed subjects for {reader}")
        for k in ("errors", "accepted", *rm.METRICS):
            if actual[k] != expected[k] and (
                None in (actual[k], expected[k]) or abs(actual[k] - expected[k]) > 1e-10
            ):
                raise ValueError(f"Changed {reader} decisions for {k}")


def checks(tag, name, entry):
    if tag in TEXT_DOMAINS:
        alias = "held-" + tag
        split = "test"
        rows = load_json(p.OUTPUT / (tag + ".json"))["scores"]
        rows = [r for r in rows if r["split"] == "test"]
    else:
        alias = tag
        split = "external"
        rows = load_json(p.OUTPUT / "archives.json")[tag]["scores"]
    index = load_json(RESULTS / "text-transfer" / "assessment" / (alias + ".json"))[split]
    first = next(r for r in index if r["engine"] == "review" and r["view"] == "native" and r["model"] == name)
    second = dict(next(r for r in rows if r["source"] == name and r["view"] == "native"))
    if tag == "copywriting":
        # Only the historical material is unmasked in the passage baseline.
        masked = next(r for r in rows if r["view"] == "masked" and r["source"] == "ai")
        for k in ("issued_fpr", "human_as_human"):
            second[k] = masked[k]
        second["coverage"] = (
            second["issued_fpr"] + second["human_as_human"] + second["issued_tpr"] + second["model_as_human"]
        ) / 2
        second["errors_per_input"] = (second["issued_fpr"] + second["model_as_human"]) / 2
        second.update(
            accepted=round(second["coverage"] * second["n"]),
            errors=round(second["errors_per_input"] * second["n"]),
        )
    verify(entry, first, second)


def macro(inputs):
    if len(inputs) != len(TEXT_DOMAINS):
        raise ValueError("Incomplete primary comparison")
    output = {}
    for name in inputs[0][0]["reports"]:
        point = {k: mean(v["reports"][name][k] for v, d in inputs) for k in rm.METRICS}
        bands = {k: interval(np.mean([d[name][k] for v, d in inputs], axis=0)) for k in rm.METRICS}
        output[name] = dict(**point, issued_interval=bands)
    return output


def compare_news():
    first = load_json(RESULTS / "public-audit" / "news.json")
    second = load_json(p.OUTPUT / "news.json")
    rows = list(news())
    h, _ = assess([r["human"] for r in rows])
    verify(
        h,
        next(
            r
            for r in first["humans"]
            if r["view"] == "native" and r["reader"] == "review" and r["topic"] == "all"
        ),
        next(r for r in second["humans"] if r["topic"] == "all"),
    )
    pairs = [r for r in rows if set(r) == {"human", *public_text.CHINESE}]
    out = {}
    for model in public_text.CHINESE:
        entry, _ = assess([r[side] for r in pairs for side in ("human", model)])
        verify(
            entry,
            next(
                r
                for r in first["comparisons"]
                if r["cohort"] == "all_nine"
                and r["model"] == model
                and r["reader"] == "review"
                and r["view"] == "native"
            ),
            next(r for r in second["comparisons"] if r["cohort"] == "all_nine" and r["model"] == model),
        )
        out[model] = entry
    return dict(human=h, common=out)


def main():
    accum = defaultdict(list)
    primary = {}
    archives = {}
    for tag in [*sorted(TEXT_DOMAINS), *sorted(passage_inputs.ARCHIVES)]:
        data = list(readings(tag))
        main_domain = tag in TEXT_DOMAINS
        out = {}
        for model in SOURCES if main_domain else MODELS:
            scores = assess([r[k] for r in data for k in ("human", model)])
            item = scores[0]
            checks(tag, model, item)
            out[model] = item
            if main_domain:
                accum[model].append(scores)
        (primary if main_domain else archives)[tag] = out
        print(tag, len(data), flush=True)
    summary = {model: macro(values) for model, values in accum.items()}
    result = dict(draws=DRAWS, domains=primary, archives=archives, macro=summary, news=compare_news())
    save_json(SUMMARY, result)
    print("complete", summary["ai"]["both"]["issued_fpr"], flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        main()
