"""Measure sensitivity to human resubmission and model polishing of the very same first draft."""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter

import numpy as np

from . import (
    challenge_generate,
    drafts,
    review_metrics,
    segments,
    short_inputs,
    short_study,
)
from .catalog import RESULTS, load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, write
from .metrics import paired

MEASURED = drafts.HOME / "measurements.jsonl.gz"
RECEIPT = drafts.HOME / "responses.json"
OUT = RESULTS / "drafts"
CACHE = "abstracts"
DRAWS = 2000
MINIMUM = 20
SIDES = ("first", "last")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:\s*\\?%)?(?!\w)")


def numerals(s):
    return {re.sub(r"[\\\s]", "", num) for num in NUMBER.findall(s)}


def distance(a, b):
    """Levenshtein distance, symmetric unit insertion/deletion/substitution cost."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        d = [i]
        for j, y in enumerate(b, 1):
            d.append(min(prev[j] + 1, d[-1] + 1, prev[j - 1] + int(x != y)))
        prev = d
    return prev[-1]


def properties(t, words, first, shared):
    units = drafts.tokens(t)
    numbers = numerals(t)
    return dict(
        present=bool(t.strip()),
        units=len(units),
        changes=distance(words, units),
        introduced=len(numbers - first),
        shared_kept=len(numbers & shared),
        initial_kept=len(numbers & first),
        numbers=len(numbers),
    )


def signature():
    return dict(
        reader=segments.VERSION,
        version=drafts.VERSION,
        responses=sha256(RECEIPT),
        data=sha256(MEASURED),
        selection=sha256(drafts.SELECTION),
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
    )


def package():
    from .fragments import tokenizer

    start = time.monotonic()
    todo = {r["case"]: r for r in drafts.jobs()}
    answers = {m: challenge_generate.read_existing(m, todo, drafts.GENERATIONS) for m in MODELS}
    if any(set(rows) != set(todo) for rows in answers.values()):
        raise ValueError("Incomplete revisions")
    tok = tokenizer()
    measurements, requests, tasks = [], [], {}

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    for r in drafts.subjects():
        case = r["case"]
        texts = {k: r[k] for k in SIDES}
        if r["request"]:
            texts.update({m: answers[m][case]["answer"] for m in MODELS})
        words = drafts.tokens(r["first"])
        source = numerals(r["first"])
        shared = source & numerals(r["last"])
        row = dict(case=case, initial=len(source), common=len(shared), sides={})
        for key, value in texts.items():
            stats = properties(value, words, source, shared)
            if key in MODELS:
                stats.update({k: answers[key][case][k] for k in ("input_tokens", "tokens", "clipped")})
            row["sides"][key] = stats
            if stats["present"]:
                obs, _ = short_inputs.record(value, drafts.D, tok, register, True)
                requests.append(dict(case=case, y=key, views=dict(native=obs)))
        measurements.append(row)
    write(MEASURED, measurements)
    save_json(
        RECEIPT,
        dict(
            selection=sha256(drafts.SELECTION),
            measurements=sha256(MEASURED),
            models={m: sha256(drafts.GENERATIONS / (m + ".jsonl")) for m in MODELS},
            unique=len(todo),
        ),
    )
    short_inputs.publish_tasks(CACHE, drafts.WORK / CACHE, tasks, requests, signature(), start)


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    short_inputs.score(CACHE, model, codec, device, batch, drafts.WORK, OUT, signature())


def inputs():
    meta = load_json(drafts.SELECTION)
    reply = load_json(RECEIPT)
    if (
        meta["version"] != drafts.VERSION
        or meta["sources"] != drafts.hashes()
        or meta["public"] != sha256(drafts.PAPERS)
        or reply["selection"] != sha256(drafts.SELECTION)
        or reply["measurements"] != sha256(MEASURED)
        or set(reply["models"]) != set(MODELS)
    ):
        raise ValueError("Unverified historical revisions")
    data = list(read(drafts.PAPERS))
    if (
        len(data) != len({r["group"] for r in data})
        or len(data) != len({r["paper"] for r in data})
        or sum(r["request"] for r in data) != reply["unique"]
    ):
        raise ValueError("Duplicate authors, papers or assignments")
    scores = short_inputs.inputs(CACHE, OUT, signature())
    for r, m in zip(data, read(MEASURED), strict=True):
        a, b = r["dates"]
        if (
            r["case"] != m["case"]
            or not a.startswith(str(r["year"]) + "-")
            or r["year"] not in drafts.YEARS
            or not f"{r['year'] + 1}-02-01" <= b < "2022-01-01"
            or r["kind"] not in ("stable", "revision")
            or (r["request"] and r["kind"] != "revision")
            or set(m["sides"]) != set(SIDES + MODELS if r["request"] else SIDES)
        ):
            raise ValueError("Missing or ineligible version")
        r.update(m)
        orig = r["sides"]["first"]
        latest = r["sides"]["last"]
        for key, info in r["sides"].items():
            if (
                not 0 <= info["shared_kept"] <= m["common"] <= m["initial"]
                or not info["shared_kept"] <= info["initial_kept"] <= m["initial"]
                or info["initial_kept"] + info["introduced"] != info["numbers"]
            ):
                raise ValueError("Invalid number or anchor counts")
            amount = info["changes"] / max(info["units"], orig["units"])
            if not 0 <= amount <= 1:
                raise ValueError("Invalid edit distance")
            info["distance"] = amount
            if info["present"]:
                v = scores.pop((r["case"], key))["native"]
                prob, high, label, _ = short_study.evaluate("review", drafts.D, v)
                info.update(p=prob, high=high, label=label, truncated=v["clipped"])
        if (
            orig["changes"] != 0
            or latest["shared_kept"] != m["common"]
            or (r["kind"] == "stable") != (latest["changes"] == 0)
        ):
            raise ValueError("Incorrect historical version controls")
        if r["kind"] == "stable" and orig != latest:
            raise ValueError("Unchanged history scored differently")
    if scores:
        raise ValueError("Orphan draft prediction")
    return data


def change(rows, first, other, attr, draws):
    keys = [r["group"] for r in rows]
    a = [attr(r["sides"][first]) for r in rows]
    b = [attr(r["sides"][other]) for r in rows]
    stats = paired(keys, a, b, ("revisions", keys), draws=draws, tests=False)
    return dict(
        start=stats["human"], end=stats["ai"], difference=stats["diff"], interval=stats.get("interval")
    )


def compare(rows, first, second, draws):
    if len(rows) < MINIMUM:
        return {"n": len(rows)}

    def labels(r, k):
        return r["sides"][k]["label"]

    shifts = Counter(labels(r, first) + "_to_" + labels(r, second) for r in rows)
    getters = {
        "probability": lambda item: item["p"],
        "alert": lambda item: item["label"] == "model",
        "uncertain": lambda item: item["label"] == "uncertain",
        "reader_cap": lambda item: item["truncated"],
        "units": lambda item: item["units"],
        "distance": lambda item: item["distance"],
        "new_number": lambda item: item["introduced"] > 0,
    }
    record = dict(
        n=len(rows),
        transitions=dict(shifts),
        **{k: change(rows, first, second, fn, draws) for k, fn in getters.items()},
    )
    if second in MODELS:
        items = [r["sides"][k] for r in rows for k in (first, second)]
        groups = [r["group"] for r in rows for _ in range(2)]
        record["detection"] = review_metrics.assess(
            [0, 1] * len(rows),
            [v["p"] for v in items],
            groups,
            np.asarray([v["high"] for v in items]),
            [v["label"] for v in items],
            draws,
        )[0]
    return record


def numbers(rows, m, draws):
    base = [r for r in rows if r["common"] > 0]
    chosen = [r["sides"][m] for r in base]
    hits = [v["shared_kept"] == r["common"] for r, v in zip(base, chosen, strict=True)]
    keep = sum(v["shared_kept"] for v in chosen)
    out = dict(
        n=len(base),
        complete=sum(hits),
        kept=keep,
        targets=sum(r["common"] for r in base),
        introduced=sum(r["sides"][m]["introduced"] > 0 for r in rows),
        tasks=len(rows),
    )
    if len(base) >= MINIMUM:
        rates, _ = review_metrics.rates(
            [r["group"] for r in base], np.asarray(hits)[:, None], np.ones((len(base), 1)), ("rate",), draws
        )
        out["share"] = rates
    return out


def report(rows, m, draws):
    target = [r for r in rows if r["request"]]
    observed = [r for r in target if r["sides"][m]["present"]]
    no_cap = [r for r in observed if not r["sides"][m]["clipped"]]
    matched = [r for r in observed if abs(r["sides"]["last"]["distance"] - r["sides"][m]["distance"]) <= 0.05]
    return dict(
        tasks=len(target),
        missing=len(target) - len(observed),
        clipped=sum(r["sides"][m]["clipped"] for r in target),
        numbers=numbers(target, m, draws),
        numbers_uncapped=numbers(no_cap, m, draws),
        first_to_model=compare(observed, "first", m, draws),
        first_to_second=compare(observed, "first", "last", draws),
        second_to_model=compare(observed, "last", m, draws),
        uncapped=compare(no_cap, "last", m, draws),
        matched=compare(matched, "last", m, draws),
    )


def summary(draws=DRAWS):
    rows = inputs()
    humans = [r for r in rows if r["kind"] == "revision"]
    main = dict(all=compare(humans, "first", "last", draws))
    for year in drafts.YEARS:
        main[str(year)] = compare([r for r in humans if r["year"] == year], "first", "last", draws)
    out = dict(
        inputs=signature(),
        draws=draws,
        stable=len(rows) - len(humans),
        submissions=main,
        models={m: report(humans, m, draws) for m in MODELS},
    )
    save_json(OUT / "summary.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("package", "infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=40)
    a = p.parse_args()
    if a.step == "package":
        package()
    elif a.step == "infer":
        infer(a.device, a.batch)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
