"""Audited punctuation correction. Preserve all frozen measurements and source-detector inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from statistics import fmean

from . import news_translation as news
from . import quality
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import read, write

DOMAIN = news.DOMAIN
HOME = DATA / "anchor-checks"
STATS = RESULTS / "numbers"
KEYS = quality.MEASURES[DOMAIN]
VERSIONS = ("initial", "corrected", "extended")
MODEL_KEYS = dict(primary=("ai", "phi"), held=("glm9", "ministral14", "qwen9"))


def facts(source, text):
    given = quality.anchors(source)
    revised = quality.anchors(news.punctuation(source))
    if given != revised:
        raise ValueError("The 2018–20 English source anchors should be unchanged")
    return {
        name: news.anchor_counts(given, observed)
        for name, observed in (
            ("initial", quality.anchors(text)),
            ("corrected", quality.anchors(news.punctuation(text))),
            ("extended", news.relaxed(news.punctuation(text))),
        )
    }


def rates(counts):
    if set(counts) != {"year", "percent"}:
        raise ValueError("Missing number type")
    out = {}
    n = lost = extra = 0
    for key, cells in counts.items():
        if (
            set(cells) != {"count", "missed", "new"}
            or not all(type(v) is int and v >= 0 for v in cells.values())
            or cells["count"] < cells["missed"]
        ):
            raise ValueError("Invalid match counts")
        n += cells["count"]
        lost += cells["missed"]
        extra += cells["new"]
        if cells["count"]:
            out["missing_" + key] = cells["missed"] / cells["count"]
    if n:
        out["anchor_loss"] = lost / n
    out["anchor_new"] = float(extra > 0)
    return {name: round(value, 7) for name, value in out.items()}


def update(checks, x, y, version):
    start = {k: v for k, v in checks.items() if k in KEYS}

    def join(rule):
        left, right = rates(x[rule]), rates(y[rule])
        if left.keys() != right.keys():
            raise ValueError("Inconsistent anchor availability")
        return {k: [left[k], right[k]] for k in left}

    if start != join("initial"):
        raise ValueError("Raw translation changed before the punctuation check")
    checks.update(join(version))


def path(stage):
    if stage not in MODEL_KEYS:
        raise ValueError("Unknown source set")
    return HOME / (stage + ".jsonl.gz")


def bind(stage):
    m = dict(
        domain=DOMAIN,
        stage=stage,
        versions=list(VERSIONS),
        primary=schema(DOMAIN)["sha256"],
        sha256=sha256(path(stage)),
    )
    if stage == "held":
        m["challenge"] = sha256(DATA / "challenge/localization.jsonl.gz")
    return m


def values(stage):
    if load_json(HOME / (stage + ".json")) != bind(stage):
        raise ValueError("Stale number audit")
    return read(path(stage))


def apply(rows, stage, version="corrected"):
    if version not in VERSIONS:
        raise ValueError("Unknown number check version")
    audits = {r["case"]: r for r in values(stage)}
    expected = {"human", *MODEL_KEYS[stage]}
    if stage == "held":
        primary = {r["case"]: r for r in values("primary")}
    for row in rows:
        key = row["case"]
        a = audits.pop(key)
        data = a["counts"]
        if (
            row["split"] != "test"
            or a["group"] != row["group"]
            or set(data) != expected
            or any(set(rec) != set(VERSIONS) for rec in data.values())
        ):
            raise ValueError("Unmatched translation audit")
        h = data["human"]
        if stage == "held":
            core = primary.pop(key)
            if core["counts"]["human"] != h or core["group"] != row["group"]:
                raise ValueError("Different human translation")
            update(row["checks"]["ai"], h, core["counts"]["ai"], version)
        for k in MODEL_KEYS[stage]:
            if stage == "primary":
                target = row["checks"] if k == "ai" else row["other_checks"][k]
            else:
                target = row["checks"][k]
            update(target, h, data[k], version)
    if audits or (stage == "held" and primary):
        raise ValueError("Incomplete translation join")
    return rows


def prepare(stage):
    from .fragments import pairs

    d = DOMAIN
    primary = {r["case"]: r for r in matrix(d, ["test"])}
    if stage == "primary":
        source = pairs(d)
    else:
        from .challenge_pack import PRIVATE

        if sha256(PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
            raise ValueError("Unknown generators")
        source = (r for r in read(PRIVATE) if r["domain"] == d)
    s = schema(d)
    records = []
    for r in source:
        if r["split"] != "test":
            continue
        row = primary.pop(r["case"])
        if (
            row["group"] != r["group"]
            or set(r["variants"]) != set(MODEL_KEYS[stage]) - {"ai"}
            or any(
                vector(s["columns"], news.writing.features(r[k])) != x
                for k, x in zip(("human", "ai"), row["x"], strict=True)
            )
        ):
            raise ValueError("Mismatched translation source")
        data = {"human": r["human"], **r["variants"]}
        if stage == "primary":
            data["ai"] = r["ai"]
        records.append(
            dict(
                case=r["case"], group=r["group"], counts={k: facts(r["context"], v) for k, v in data.items()}
            )
        )
    if primary or len(records) != s["counts"]["test"]:
        raise ValueError("Incomplete translation cases")
    write(path(stage), sorted(records, key=lambda x: x["case"]))
    save_json(HOME / (stage + ".json"), bind(stage))
    if stage == "primary":
        apply(matrix(d, ["test"]), stage)
    else:
        from .challenge_eval import records as held

        apply(held(d, initial=True), stage)
    print(stage, len(records), flush=True)


def summary():
    from . import challenge_eval, compare

    initial = challenge_eval.records(DOMAIN, initial=True)
    primary = matrix(DOMAIN, ["test"])
    rows = {r["case"]: r for r in values("primary")}
    for rec in values("held"):
        r = rows[rec["case"]]
        if r["counts"]["human"] != rec["counts"]["human"]:
            raise ValueError("History mismatch")
        r["counts"].update(rec["counts"])
    counts = {}
    for side in ("human", *MODEL_KEYS["primary"], *MODEL_KEYS["held"]):
        panel = [r["counts"][side] for r in rows.values()]
        results = {}
        for rule in VERSIONS:
            values_for_side = [rates(s[rule]) for s in panel]
            measures = {}
            for name in KEYS:
                numbers = [v[name] for v in values_for_side if name in v]
                measures[name] = dict(
                    n=len(numbers), mean=fmean(numbers), affected=sum(v > 0 for v in numbers)
                )
            results[rule] = measures
        transitions = Counter()
        for v in panel:
            before, after = rates(v["initial"]), rates(v["corrected"])
            for k in before:
                if before[k] != after[k]:
                    transitions[k] += 1
        counts[side] = dict(rates=results, changes=dict(transitions))
    for rule in VERSIONS:
        apply(deepcopy(primary), "primary", rule)
        study = apply(deepcopy(initial), "held", rule)
        compare.export(
            STATS / (rule + "-held.csv"),
            [r for r in challenge_eval.objectives(DOMAIN, study) if r["key"] in KEYS],
        )
    payload = dict(
        sides=counts,
        items=len(rows),
        groups=len({x["group"] for x in rows.values()}),
        dependencies={k: bind(k) for k in MODEL_KEYS},
    )
    save_json(STATS / "summary.json", payload)
    print("validated", len(rows), {k: v["changes"] for k, v in counts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*MODEL_KEYS, "summary"))
    args = p.parse_args()
    if args.stage == "summary":
        summary()
    else:
        prepare(args.stage)
