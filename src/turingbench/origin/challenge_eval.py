"""Frozen attribution and paired outcomes on unseen generator families.

Prediction files contain only case keys, fixed-token outputs and margins. No new
generator record enters fitting, recalibration, evidence training or model selection.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from . import compare, direct_eval, predictions, segments, writing
from .catalog import (
    ARTIFACTS,
    RESULTS,
    domain_table,
    load_json,
    matrix,
    save_json,
    schema,
    sha256,
    vector,
)
from .challenge_pack import DOMAINS, MODELS, PRIVATE, ROOT, SIDES, equal, values
from .classify import artifacts
from .common import read, uid, write
from .decoder import ADAPTER, Codec, load_adapter, predict
from .direct import model_for
from .evidence import calibrated, score, table
from .join_text import HOLDOUT
from .metrics import grouped_metrics, interval, paired

CACHE = RESULTS / "challenge-predictions"
ENGINES = ("reference", "lora", "direct")
PRIMARY = "ai"
ANSWERERS = (PRIMARY, *MODELS)
POINTS = ("auc", "fpr", "tpr", "brier")


def records(d, *, initial=False):
    """Rejoin primary pairs by full case key, preserving original split and group."""
    path = ROOT / (d + ".jsonl.gz")
    meta = load_json(ROOT / "index.json")[d]
    if sha256(path) != meta["sha256"] or schema(d)["sha256"] != meta["measurement_sha256"]:
        raise ValueError("Measurements changed")
    originals = {v["case"]: v for v in matrix(d, HOLDOUT)}
    out = []
    for r in read(path):
        primary = originals.pop(r["case"])
        if any(r[k] != primary[k] for k in ("group", "lang", "split", "model")):
            raise ValueError("Unexpected change in a shared task")
        if set(r["x"]) - set(MODELS) or (r.get("equal") and set(r["equal"]) != set(SIDES)):
            raise ValueError("Inconsistent set of outcomes")
        r["x"].update(zip(SIDES[:2], primary["x"], strict=True))
        r["checks"][PRIMARY] = primary["checks"]
        out.append(r)
    if originals or len(out) != meta["pairs"]:
        raise ValueError("Missing comparisons")
    if d == "localization" and not initial:
        from .anchor_review import apply

        apply(out, "held")
    return out


def inputs(rows):
    for r in rows:
        for kind in ("x", "equal"):
            for name, x in sorted(r.get(kind, {}).items()):
                yield (r["case"], kind, name), x


def data_id(d, engine):
    adapter = segments.ADAPTER if engine == "direct" else ADAPTER
    return dict(
        checkpoint=sha256(adapter / "adapter_model.safetensors"),
        ref=sha256(ARTIFACTS / "reference" / (d + ".json")),
        observations=load_json(ROOT / "index.json")[d],
        engine=engine,
        domain=d,
    )


def infer(engine, device, batch, base):
    raw = defaultdict(dict)
    if engine == "direct":
        if sha256(PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
            raise ValueError("Wrong private input set")
        for r in read(PRIVATE):
            if r["domain"] != "python":
                raw[r["domain"]][r["case"]] = {"x": values(r), "equal": equal(r)}
        model, codec = model_for(device, base)
    else:
        model, tok = load_adapter(base, device)
        codec = Codec(tok)
    for d in DOMAINS:
        if d == "python" and engine == "direct":
            continue
        rows = records(d)
        deps = data_id(d, engine)
        dest = CACHE / f"{d}-{engine}.jsonl.gz"
        meta = dest.with_suffix(".json")
        if meta.exists() and dest.exists():
            info = load_json(meta)
            if info["deps"] == deps and info["sha256"] == sha256(dest):
                continue
        s, ref, _, _ = artifacts(d)
        pending = {}
        index = {}
        for key, x in inputs(rows):
            case, kind, source = key
            if kind == "x" and source in SIDES[:2]:
                continue  # use exactly the stored main-study predictions for this task
            if engine == "direct":
                text = raw[d][case][kind][source]
                if vector(s["columns"], writing.features(text)) != x:
                    raise ValueError("Raw answer differs from archived measurements")
                entry = segments.segment(text, codec.tok.backend_tokenizer)
                j = segments.key(d, entry)
            else:
                j = tuple(x)
                entry = table(ref, x)
            index[key] = j
            pending[j] = entry
        pred = predict(model, codec, d, list(pending.values()), device, batch)
        lookup = dict(zip(pending, pred, strict=True))
        write(dest, (dict(key=k, **lookup[j]) for k, j in index.items()))
        save_json(meta, dict(sha256=sha256(dest), deps=deps))
        print(engine, d, len(rows), len(pending), flush=True)


def probabilities(d, engine, rows):
    _, ref, configs, _ = artifacts(d)
    if engine == "direct":
        configs = load_json(ARTIFACTS / "direct-calibration" / (d + ".json"))
    cal = configs[engine]
    scores = {}
    if engine == "reference":
        return cal, {k: calibrated(score(ref, x), cal) for k, x in inputs(rows)}
    path = CACHE / f"{d}-{engine}.jsonl.gz"
    info = load_json(path.with_suffix(".json"))
    if info["deps"] != data_id(d, engine) or sha256(path) != info["sha256"]:
        raise ValueError("Stale transfer results")
    cached = {tuple(v["key"]): v["margin"] for v in read(path)}
    if engine == "direct":
        primary = direct_eval.replay(d)
    else:
        primary = predictions.replay(d)
    for k, x in inputs(rows):
        if k[1] == "x" and k[2] in SIDES[:2]:
            entry = (
                primary[k[0]]["x"][int(k[2] == "ai")]
                if engine == "direct"
                else primary[uid(predictions.VERSION, d, x)]
            )
            z = entry["margin"]
        else:
            z = cached.pop(k)
        scores[k] = calibrated(z, cal)
    if cached:
        raise ValueError("Prediction without task")
    return cal, scores


def objectives(d, rows):
    """CIs conditional on all frozen prompt/reference pools. No new significance tests."""
    effects = defaultdict(list)
    for r in rows:
        for gen in ANSWERERS:
            outcomes = dict(r["checks"].get(gen, {}))
            outcomes.pop("reuse", None)
            if "repeated" in r:
                outcomes["bank"] = [r["repeated"][m] for m in ("human", gen)]
            for k, (a, b) in outcomes.items():
                idx = r["split"], gen, k
                for lang in ("all", r["lang"]):
                    effects[idx, lang].append((r["group"], a, b))
    names = {**schema(d)["checks"], "bank": "扣除提示窗口后在留出半组短语库中的复用率"}
    for (idx, lang), samples in sorted(effects.items()):
        split, gen, k = idx
        if lang != "all" and len(samples) == len(effects[idx, "all"]):
            continue
        estimate = paired(*zip(*samples), ("challenge", d, idx, lang), draws=1000, tests=False)
        yield dict(domain=d, split=split, model=gen, lang=lang, key=k, measure=names[k], **estimate)


def cuts(rows, split):
    base = [r for r in rows if r["split"] == split]
    if not base:
        return
    languages = {r["lang"] for r in base}
    complete = [r for r in base if set(r["x"]) == set(SIDES)]
    for gen in ANSWERERS:
        available = [r for r in base if gen in r["x"]]
        yield "x", "all", gen, available
        yield "common", "all", gen, complete
        if gen in MODELS:
            yield "uncapped", "all", gen, [r for r in available if not r["audit"][gen]["clipped"]]
        yield "equal", "all", gen, [r for r in base if r.get("equal")]
        if len(languages) > 1:
            for lang in sorted(languages):
                for kind, selection in (("x", available), ("equal", [r for r in base if r.get("equal")])):
                    yield kind, lang, gen, [r for r in selection if r["lang"] == lang]


def study(d, rows, engine, draws):
    cal, lookup = probabilities(d, engine, rows)
    out = []
    for split in sorted(HOLDOUT):
        anchor = {}
        for kind, lang, gen, selected in cuts(rows, split):
            if not selected:
                continue
            variant = "equal" if kind == "equal" else "x"
            prob = [lookup[r["case"], variant, k] for r in selected for k in ("human", gen)]
            group = [r["group"] for r in selected for _ in range(2)]
            estimates, dist = grouped_metrics([0, 1] * len(selected), prob, group, cal, draws)
            rec = dict(
                domain=d, engine=engine, split=split, kind=kind, lang=lang, model=gen, pairs=len(selected)
            )
            rec.update({k: estimates[k] for k in ("groups", *POINTS, "ece", "mean_human", "mean_model")})
            rec["within_prompt"] = float(
                np.mean([int(a > b) + 0.5 * int(a == b) for a, b in zip(prob[1::2], prob[::2], strict=True)])
            )
            for k, q in estimates.get("interval", {}).items():
                if q is not None:
                    rec[k + "_lo"], rec[k + "_hi"] = q
            if kind in {"common", "equal"}:
                # Identical groups in the same order give identical cluster draws.
                if gen == PRIMARY:
                    anchor[kind, lang] = estimates, dist, group
                else:
                    base, base_draws, baseline_group = anchor[kind, lang]
                    if group != baseline_group:
                        raise ValueError("Paired comparison on different tasks")
                    for k in ("auc", "brier", "tpr"):
                        title = "delta_" + k
                        rec[title] = estimates[k] - base[k]
                        if k in dist:
                            ci = interval(dist[k] - base_draws[k])
                            if ci:
                                rec[title + "_lo"], rec[title + "_hi"] = ci
            out.append(rec)
    return out


def macro(rows):
    """Same weight for each of the twelve text domains. Code is reported separately."""
    cells = defaultdict(list)
    for r in rows:
        if r["domain"] in writing.TEXT_DOMAINS and r["split"] == "test" and r["lang"] == "all":
            cells[r["engine"], r["kind"], r["model"]].append(r)
    out = []
    for (engine, kind, model), vs in sorted(cells.items()):
        if set(v["domain"] for v in vs) != writing.TEXT_DOMAINS:
            raise ValueError("Missing text domain")
        numbers = {name: mean(v[name] for v in vs) for name in (*POINTS, "ece", "within_prompt")}
        out.append(
            dict(
                engine=engine,
                kind=kind,
                model=model,
                domains=len(vs),
                pairs=sum(q["pairs"] for q in vs),
                **numbers,
            )
        )
    return out


def export(path, rows):
    names = ["domain", "label", "engine", "split", "kind", "lang", "model", "pairs", "groups"]
    names += sorted(set().union(*(r.keys() for r in rows)) - set(names))
    table = domain_table()
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                dict(
                    label=table[r["domain"]]["label"],
                    **{k: round(z, 9) if isinstance(z, float) else z for k, z in r.items()},
                )
            )


def summary(draws=1000):
    rows, checks, status = [], [], {}
    for d in DOMAINS:
        sample = records(d)
        checks.extend(objectives(d, sample))
        if d == "python":
            for split in sorted(HOLDOUT):
                status[split] = {
                    m: dict(Counter(r["status"][m] for r in sample if r["split"] == split)) for m in SIDES
                }
        for e in ENGINES:
            if e != "direct" or d != "python":
                rows.extend(study(d, sample, e, draws))
        print("scored", d, len(sample), flush=True)
    export(RESULTS / "challenge-scores.csv", rows)
    compare.export(RESULTS / "challenge-outcomes.csv", checks)
    save_json(RESULTS / "challenge-summary.json", dict(text=macro(rows), code=status))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["lora", "direct", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", type=int, default=48)
    opt = p.parse_args()
    if opt.stage == "summary":
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
    else:
        import torch

        torch.set_num_threads(4)
        infer(opt.stage, opt.device, opt.batch, opt.base)
