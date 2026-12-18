"""Origin metrics with the domain hidden. Score the entire route, including wrong suggestions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .catalog import (
    ARTIFACTS,
    DATA,
    RESULTS,
    load_json,
    matrix,
    save_json,
    schema,
    sha256,
    vector,
)
from .classify import artifacts, input_flags, observed_language, text_observation
from .common import read, uid, write
from .decision import decide
from .decoder import ADAPTER, Codec, load_adapter, predict
from .evidence import VERSION, calibrated, score, table
from .metrics import grouped_metrics
from .predictions import replay
from .routes import ROUTES

CACHE = RESULTS / "automatic.jsonl.gz"


def prepare_image():
    """Routing inputs use fixed visual scale. Recompute only missing photo-scale vectors."""
    import cv2

    from .pixels import features

    cv2.setNumThreads(1)
    meta = defaultdict(dict)
    for r in read(RESULTS / "routing-image.jsonl.gz"):
        meta[r["case"]][r["side"]] = r
    photo = {r["case"]: r["x"] for r in read(DATA / "photo-routing.jsonl.gz")}
    special = {}
    for study in ("ui", "chart", "design"):
        for r in read(f"work/{study}.jsonl.gz"):
            key = r["case"]
            for side, s in meta.get(key, {}).items():
                if s["predicted"] == "photo":
                    special[key, side] = vector(schema("photo")["columns"], features(r[side], "photo"))
    for key, items in meta.items():
        for j, side in enumerate(("human", "ai")):
            rec = items[side]
            if rec["domain"] == "photo" and rec["predicted"] != "photo":
                rec["x"] = photo[key][j]
            if rec["predicted"] == "photo" and rec["domain"] != "photo":
                rec["x"] = special[key, side]
            yield rec


def prepare_text():
    # Match actual CLI routing, including code/JSON heuristics. Never publish lexical n-grams.
    for study in ("text", "abstracts", "qa-cases"):
        for r in read(f"work/{study}.jsonl.gz"):
            if r["split"] not in ("test", "external"):
                continue
            for side in ["human", "ai"]:
                rec = {k: r[k] for k in ("case", "split", "domain")}
                rec["side"] = side
                try:
                    d, data, choices, text = text_observation(r[side])
                except ValueError:
                    # Count unavailable inputs. Preserve their denominator in the metrics.
                    rec.update(predicted=None, confidence=0)
                else:
                    rec.update(predicted=d, confidence=choices[0]["probability"] if choices else 1.0)
                    if text:
                        rec["script"] = observed_language(text)
                    else:
                        rec["x"] = vector(schema(d)["columns"], data)
                yield rec


def prepare(kind):
    fn = prepare_image if kind == "image" else prepare_text
    rows = list(fn())
    print(kind, len(rows), "routes", Counter(r["predicted"] for r in rows), flush=True)
    write(DATA / f"automatic-{kind}.jsonl.gz", rows)


def inputs():
    for kind in ("image", "text"):
        lookup = {(r["case"], r["side"]): r for r in read(DATA / f"automatic-{kind}.jsonl.gz")}
        for actual in load_json(ROUTES / f"{kind}.json")["domains"]:
            for row in matrix(actual, ["test", "external"]):
                for i, side in enumerate(["human", "ai"]):
                    item = lookup.pop((row["case"], side))
                    if actual != item["domain"] or row["split"] != item["split"]:
                        raise ValueError("Mismatched route")
                    d = item["predicted"]
                    x = item.get("x", row["x"][i])
                    if d and len(x) != len(schema(d)["columns"]):
                        raise ValueError("Wrong measurement schema")
                    yield dict(
                        **item,
                        kind=kind,
                        y=i,
                        group=row["group"],
                        vec=x,
                        id=uid(VERSION, d, x) if d else None,
                    )
        if lookup:
            raise ValueError("Unaccounted route")


def fingerprints(rows):
    names = sorted({r["predicted"] for r in rows if r["predicted"]})
    files = [DATA / f"automatic-{kind}.jsonl.gz" for kind in ("image", "text")]
    files.extend(ARTIFACTS / "reference" / f"{d}.json" for d in names)
    files.extend(
        [
            ADAPTER / "adapter_model.safetensors",
            ROUTES / "text.npy",
            ROUTES / "image.json",
            ROUTES / "text.json",
        ]
    )
    return uid(VERSION, [sha256(f) for f in files])


def infer(device, batch, base):
    """Reuse evaluated inputs only when the prompt domain, vector and checkpoint all match."""
    rows = list(inputs())
    pending = defaultdict(dict)
    for r in rows:
        if r["predicted"]:
            pending[r["predicted"]][r["id"]] = r["vec"]
    model = None

    def records():
        nonlocal model
        codec = None
        for d, queries in sorted(pending.items()):
            cache = replay(d)
            known = sorted(set(queries) & set(cache))
            missing = sorted(set(queries) - set(cache))
            print(d, "cached", len(known), "new", len(missing), flush=True)
            for k in known:
                yield cache[k]
            if not missing:
                continue
            if model is None:
                model, tok = load_adapter(base, device)
                codec = Codec(tok)
            ref = load_json(ARTIFACTS / "reference" / f"{d}.json")["reference"]
            probs = [table(ref, queries[k]) for k in missing]
            answers = predict(model, codec, d, probs, device, batch)
            for k, pred in zip(missing, answers, strict=True):
                yield dict(id=k, **pred)

    write(CACHE, records())
    save_json(RESULTS / "automatic-cache.json", dict(fingerprint=fingerprints(rows), sha256=sha256(CACHE)))


def summary(records):
    meta = load_json(RESULTS / "automatic-cache.json")
    if meta["fingerprint"] != fingerprints(records) or meta["sha256"] != sha256(CACHE):
        raise ValueError("Recompute the automatic cache after model or route changes")
    cache = {r["id"]: r for r in read(CACHE)}
    buckets = defaultdict(list)
    for r in records:
        d = r["predicted"]
        for engine in ("reference", "lora"):
            key = engine, r["kind"], r["domain"], r["split"]
            if not d:
                buckets[key].append((r, 0.5, 1.0, "uncertain"))
                continue
            s, ref, cals, _ = artifacts(d)
            cal = cals[engine]
            z = score(ref, r["vec"]) if engine == "reference" else cache[r["id"]]["margin"]
            p = calibrated(z, cal)
            flags = input_flags(r["vec"], s, ref, cals, r["confidence"], r.get("script"))
            result, _ = decide(cal, p, p, flags)
            buckets[key].append((r, p, cal["high"], result))
    out = []
    for (engine, kind, domain, split), items in sorted(buckets.items()):
        rows, probs, high, decisions = zip(*items)
        groups = [r["group"] for r in rows]
        y = np.array([r["y"] for r in rows])
        ok = np.array([r["predicted"] == domain for r in rows])
        accepted = np.array([v != "uncertain" for v in decisions])
        pos = np.array([v == "model" for v in decisions])
        m, _ = grouped_metrics(y, probs, groups, {"high": np.asarray(high)}, 1000)
        m.update(
            engine=engine,
            kind=kind,
            domain=domain,
            split=split,
            route_accuracy=float(ok.mean()),
            unavailable=sum(not r["predicted"] for r in rows),
            coverage=float(accepted.mean()),
            accepted=int(accepted.sum()),
            errors=int(((pos != y) & accepted).sum()),
            issued_fpr=float(pos[y == 0].mean()),
            issued_tpr=float(pos[y == 1].mean()),
            wrong_domain_issued=int((~ok & accepted).sum()),
        )
        out.append(m)
    save_json(RESULTS / "automatic.json", out)
    for kind in ("text", "image"):
        for engine in ("reference", "lora"):
            sub = [r for r in out if r["engine"] == engine and r["kind"] == kind and r["split"] == "test"]
            print(
                kind,
                engine,
                {
                    k: round(float(np.mean([r[k] for r in sub])), 4)
                    for k in ("route_accuracy", "auc", "brier", "coverage", "issued_fpr", "issued_tpr")
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["text", "image", "infer", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--base")
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage in ("text", "image"):
            prepare(a.stage)
        elif a.stage == "infer":
            infer(a.device, a.batch, a.base)
        else:
            summary(list(inputs()))
