"""Out-of-corpus scoring on dialog and story sets with archival ratings.

Use each prompt equally. For origin diagnostics, replicate within-prompt human/model
combinations to balance the two classes, but resample only whole prompts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from . import dialogue, human_ratings, segments
from .catalog import ARTIFACTS, RESULTS, load_json, save_json, schema, sha256, vector
from .classify import artifacts
from .common import read, uid, write
from .decoder import ADAPTER, Codec, load_adapter, predict
from .direct import model_for
from .direct_eval import hanna
from .evidence import calibrated, score, table
from .metrics import calibration_bins, grouped_metrics
from .writing import TOKEN, features, prefix

TASKS = {"pc": "context-recall", "tc": "context-recall", "hanna": "fiction"}
CACHE = RESULTS / "held-predictions"
ENGINES = ("reference", "lora", "direct")


def items(dataset, with_text=False):
    if dataset == "hanna":
        stories = {r["case"]: {"Human": r["human"], **r["variants"]} for r in hanna()} if with_text else None
        for r in read(human_ratings.HOME / "hanna.jsonl.gz"):
            texts = stories.pop(r["case"]) if with_text else {}
            if with_text:
                n = min(48, min(len(TOKEN.findall(t)) for t in texts.values()))
            for k, vs in r["ratings"].items():
                votes = np.mean(vs, axis=0)
                for variant in ("x", "equal"):
                    if k not in r[variant]:
                        continue
                    q = dict(
                        uid=uid("transfer", dataset, r["case"], k, variant),
                        group=r["group"],
                        system=k,
                        y=int(k != "Human"),
                        variant=variant,
                        x=r[variant][k],
                        ratings=dict(zip(human_ratings.STORIES, votes.tolist(), strict=True)),
                    )
                    if with_text:
                        q["text"] = texts[k] if variant == "x" else prefix(texts[k], n)
                    yield q
        if stories:
            raise ValueError("Unmatched held-out story")
    else:
        raw = {r["case"]: r["text"] for r in dialogue.inputs(dataset)} if with_text else {}
        for r in read(dialogue.path(dataset)):
            q = dict(
                uid=r["case"],
                group=r["group"],
                system=r["system"],
                y=int(not r["human"]),
                x=r["x"],
                variant="x",
                ratings={k: mean(v) for k, v in r["ratings"].items()},
            )
            if with_text:
                q["text"] = raw.pop(q["uid"])
            yield q
        if raw:
            raise ValueError("Unmatched held-out dialogue")


def provenance(engine, d, rows):
    keys = uid([{k: r[k] for k in ("uid", "x")} for r in rows])
    adapter = segments.ADAPTER if engine == "direct" else ADAPTER
    return dict(
        checkpoint=sha256(adapter / "adapter_model.safetensors"),
        study=sha256(ARTIFACTS / "reference" / f"{d}.json"),
        records=keys,
        domain=d,
    )


def path(dataset, engine):
    return CACHE / f"{dataset}-{engine}.jsonl.gz"


def infer(engine, device, batch, base, tasks=TASKS, reader=items):
    if engine == "direct":
        model, codec = model_for(device, base)
    else:
        model, t = load_adapter(base, device)
        codec = Codec(t)
    for name, d in tasks.items():
        raw = engine == "direct"
        rows = list(reader(name, raw))
        if raw:
            columns = schema(d)["columns"]
            for r in rows:
                if vector(columns, features(r["text"])) != r["x"]:
                    raise ValueError("Review data and raw observations differ")
            prompts = [segments.segment(r["text"], codec.tok.backend_tokenizer) for r in rows]
        else:
            ref = artifacts(d)[1]
            prompts = [table(ref, r["x"]) for r in rows]
        predictions = predict(model, codec, d, prompts, device, batch)
        if raw:
            for v, q in zip(predictions, prompts, strict=True):
                v["clipped"] = q["clipped"]
        dest = path(name, engine)
        write(dest, (dict(uid=r["uid"], **v) for r, v in zip(rows, predictions, strict=True)))
        save_json(dest.with_suffix(".meta.json"), dict(deps=provenance(engine, d, rows), sha256=sha256(dest)))
        print(name, len(rows), flush=True)


def predictions(name, engine, d, rows):
    if engine == "reference":
        ref = artifacts(d)[1]
        return [score(ref, r["x"]) for r in rows]
    p = path(name, engine)
    meta = load_json(p.with_suffix(".meta.json"))
    if meta["deps"] != provenance(engine, d, rows) or meta["sha256"] != sha256(p):
        raise ValueError("Stale predictions")
    out = []
    for v, r in zip(read(p), rows, strict=True):
        if v["uid"] != r["uid"]:
            raise ValueError("Changed rating record order")
        out.append(v["margin"])
    return out


def diagnostic(rows, cal):
    by_system = defaultdict(list)
    for v in rows:
        by_system[v["system"]].append(v)
    result = {}
    for system, items_v in by_system.items():
        pred = np.array([q["p"] for q in items_v])
        high = pred > cal["high"]
        rho = {}
        for key in items_v[0]["ratings"]:
            values = np.array([q["ratings"][key] for q in items_v])
            valid = np.ptp(values) > 0 and np.ptp(pred) > 0
            rho[key] = float(spearmanr(pred, values).statistic) if valid else None
        result[system] = dict(
            items=len(pred),
            y=items_v[0]["y"],
            flagged=float(high.mean()),
            average_p=float(pred.mean()),
            spearman=rho,
        )
    return result


def study(name, d, engine, rows, variant, cal, lookup):
    unique = []
    pool = defaultdict(lambda: [[], []])
    for r, z in zip(rows, lookup, strict=True):
        if r["variant"] != variant:
            continue
        value = calibrated(z, cal)
        unique.append(dict(**r, p=value))
        pool[r["group"]][r["y"]].append(value)
    counts = {tuple(map(len, lists)) for lists in pool.values()}
    if len(counts) != 1 or min(next(iter(counts))) == 0:
        raise ValueError("Inconsistent participant sets")
    groups = []
    labels = []
    p = []
    for g, (a, b) in pool.items():
        for x, z in product(a, b):
            groups.extend([g, g])
            labels.extend([0, 1])
            p.extend([x, z])
    m, _ = grouped_metrics(labels, p, groups, cal, 1000)
    for field in ("real", "synthetic", "n"):
        m.pop(field)
    genuine = sum(r["y"] == 0 for r in unique)
    systems = diagnostic(unique, cal)
    return dict(
        dataset=name,
        domain=d,
        engine=engine,
        variant=variant,
        real=genuine,
        synthetic=len(unique) - genuine,
        balanced_cells=len(labels),
        systems=systems,
        calibration_curve=calibration_bins(labels, p),
        **m,
    )


def calibration(d, engine):
    return (
        load_json(ARTIFACTS / "direct-calibration" / (d + ".json"))["direct"]
        if engine == "direct"
        else artifacts(d)[2][engine]
    )


def summary(engines=ENGINES):
    out = []
    for name, d in TASKS.items():
        rows = list(items(name))
        for engine in engines:
            cal = calibration(d, engine)
            margins = predictions(name, engine, d, rows)
            for variant in sorted({r["variant"] for r in rows}):
                m = study(name, d, engine, rows, variant, cal, margins)
                print(name, engine, variant, m["groups"], round(m["auc"], 3), round(m["fpr"], 3), flush=True)
                out.append(m)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["lora", "direct", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    if a.stage == "summary":
        save_json(RESULTS / "rated-transfer.json", summary())
    else:
        import torch

        torch.set_num_threads(4)
        infer(a.stage, a.device, a.batch, a.base)
