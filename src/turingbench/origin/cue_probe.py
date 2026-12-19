"""Intervene on the four public cue tokens, keeping held-out inputs fixed."""

from __future__ import annotations

import argparse
import math
import os

from . import decoder, direct, direct_eval, evidence, predictions, segments
from .catalog import (
    ARTIFACTS,
    CORE,
    DOMAINS,
    EXTRA,
    RESULTS,
    load_json,
    matrix,
    save_json,
)
from .common import read, uid, write
from .writing import TEXT_DOMAINS

OUT = RESULTS / "evidence"
VERSIONS = {"table": DOMAINS, "direct": sorted(TEXT_DOMAINS)}
FORCED = ("replay", "empty", "exchange")
CONDITIONS = ("base", "normal", *FORCED)
LIMIT = 256


def selected(d):
    return sorted(matrix(d, ["test"]), key=lambda r: uid("cue-probe", r["case"]))[:LIMIT]


def perturb(codes):
    if len(codes) != 4 or set(codes) - set(evidence.CUES + evidence.EMPTY):
        raise ValueError("Expected four public evidence symbols")
    return (codes, evidence.EMPTY * 4, codes[2:] + codes[:2])


def cases(engine, d, tok):
    rows = selected(d)
    if engine == "table":
        ref = load_json(ARTIFACTS / "reference" / f"{d}.json")["reference"]
        return rows, [evidence.table(ref, x) for r in rows for x in r["x"]]
    from .fragments import pairs

    keys = {r["case"] for r in rows}
    raw = {r["case"]: r for r in pairs(d) if r["case"] in keys and r["split"] == "test"}
    return rows, [
        segments.segment(raw[r["case"]][side], tok.backend_tokenizer)
        for r in rows
        for side in ("human", "ai")
    ]


def last_token(model, codec, encoded, prefixes, device):
    """Identical input order, prefix length and padding for every forced condition."""
    import torch

    complete = [e + codec.answer(prefix) for e, prefix in zip(encoded, prefixes, strict=True)]
    x, mask = codec.pad_left(complete, device)
    with torch.inference_mode():
        y = model(
            input_ids=x,
            attention_mask=mask,
            position_ids=decoder.positions(mask),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1, :]
        a, b = (codec.ids[c] for c in evidence.LABELS)
        return (y[:, b].float() - y[:, a].float()).tolist()


def score(model, codec, d, problems, trained, device, batch):
    encoded = codec.encode(d, problems)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out = [None] * len(encoded)
    for i in range(0, len(order), batch):
        ix = order[i : i + batch]
        enc = [encoded[j] for j in ix]
        decoded = decoder.decode(model, codec, [problems[j] for j in ix], enc, device)
        if trained:
            changes = list(zip(*(perturb(v["codes"]) for v in decoded), strict=True))
            for key, forced in zip(FORCED, changes, strict=True):
                values = last_token(model, codec, enc, forced, device)
                for r, v in zip(decoded, values, strict=True):
                    r[key] = v
        for j, r in zip(ix, decoded, strict=True):
            out[j] = r
    return out


def infer(engine, trained, device, batch):
    import torch

    torch.set_num_threads(4)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if trained:
        adapter = decoder.ADAPTER if engine == "table" else segments.ADAPTER
        model, tok = decoder.load_adapter(device=device, adapter=adapter)
    else:
        model, tok = decoder.load_base(device=device)
        model.eval()
    codec = (decoder.Codec if engine == "table" else direct.PassageCodec)(tok)

    def all_rows():
        for d in VERSIONS[engine]:
            rows, inputs = cases(engine, d, tok)
            out = score(model, codec, d, inputs, trained, device, batch)
            for i, row in enumerate(rows):
                yield dict(domain=d, case=row["case"], pair=out[2 * i : 2 * i + 2])
            print(d, len(rows), "pairs", flush=True)

    write(OUT / (engine + ("-trained" if trained else "-base") + ".jsonl.gz"), all_rows())


def unpack(engine):
    streams = [read(OUT / f"{engine}-{k}.jsonl.gz") for k in ("base", "trained")]
    for d in VERSIONS[engine]:
        base = []
        trained = []
        old = []
        selected_rows = selected(d)
        cache = (predictions.replay if engine == "table" else direct_eval.replay)(d)
        for row in selected_rows:
            k = row["case"]
            for stream, out in zip(streams, (base, trained), strict=True):
                rec = next(stream)
                if rec["case"] != k or rec["domain"] != d or len(rec["pair"]) != 2:
                    raise ValueError("Expected the original deterministic pair sample")
                for r in rec["pair"]:
                    perturb(r["codes"])
                    if not 0 <= r["valid"] <= 5 or not all(
                        math.isfinite(r[key])
                        for key in (("margin", *FORCED) if out is trained else ("margin",))
                    ):
                        raise ValueError("Invalid observation")
                    out.append(r)
            if engine == "table":
                old.extend(cache[uid(evidence.VERSION, d, x)] for x in row["x"])
            else:
                old.extend(cache[k]["x"])
        del cache
        yield d, [r["group"] for r in selected_rows], base, trained, old
    if any(next(s, None) is not None for s in streams):
        raise ValueError("Unexpected material after the last held-out task")


def auc_weights(paired, w):
    """Pair-weighted Mann–Whitney statistic with ties counted as half a win."""
    import numpy as np

    h, m = paired.T
    order = np.argsort(h)
    hs = h[order]
    lo, hi = (np.searchsorted(hs, m, side=s) for s in ("left", "right"))
    p = w / w.sum(axis=1, keepdims=True)
    cumulative = np.column_stack((np.zeros(len(w)), np.cumsum(p[:, order], axis=1)))
    return 0.5 * np.sum(p * (cumulative[:, lo] + cumulative[:, hi]), axis=1)


def summarize():
    import numpy as np

    from .metrics import interval, rand

    draws = 2000
    weights = {}
    summary = {}
    by_domain = {}

    def auc_stats(aucs):
        def estimate(a):
            return {"estimate": float(a[0]), "ci": interval(a[1:])}

        result = {k: estimate(v) for k, v in aucs.items()}
        for a, b in [("normal", "base"), ("replay", "normal"), ("empty", "replay"), ("exchange", "replay")]:
            result[f"{a}_minus_{b}"] = estimate(aucs[a] - aucs[b])
        return result

    def describe(keys):
        subset = [results[key] for key in keys]

        def counts(col):
            return sum(x[col] for x in subset)

        raw = {k: np.concatenate([x["values"][k] for x in subset]) for k in CONDITIONS}
        avg = {k: np.mean([x["aucs"][k] for x in subset], axis=0) for k in CONDITIONS}
        gaps = {}
        for a, b in [("replay", "normal"), ("empty", "replay"), ("exchange", "replay")]:
            delta = raw[a] - raw[b]
            gaps[f"{a}_vs_{b}"] = dict(
                median_abs=float(np.median(np.abs(delta))),
                mean_abs=float(np.abs(delta).mean()),
                flips=int(((raw[a] > 0) != (raw[b] > 0)).sum()),
                positive_to_other=int(((raw[b] > 0) & (raw[a] <= 0)).sum()),
                over_008=int((np.abs(delta) >= segments.MIN_CHANGE).sum()),
            )
        if all(k.startswith("direct/") for k in keys):
            difference = np.concatenate([x["number"] for x in subset])
            moved = difference * (raw["replay"] - raw["exchange"])
            gaps["exchange_given_imbalance"] = dict(
                unequal=int((difference != 0).sum()),
                same_sign=int((moved > 0).sum()),
                opposite=int((moved < 0).sum()),
            )
        return dict(
            domains=len(subset),
            pairs=len(raw["normal"]) // 2,
            groups=len(set().union(*(x["groups"] for x in subset))),
            auc=auc_stats(avg),
            change=gaps,
            modified=counts("modified"),
            baseline_valid=counts("baseline_valid"),
            trained_valid=counts("trained_valid"),
            vs_prior=dict(
                different_codes=counts("different_codes"), max_abs=max(x["old_gap"] for x in subset)
            ),
        )

    results = {}
    for engine in VERSIONS:
        for d, g, base, trained, old in unpack(engine):
            key = engine + "/" + d
            for k in sorted(set(g)):
                if k not in weights:
                    weights[k] = np.r_[1.0, rand("cue-probe", k).exponential(size=draws)]
            w = np.column_stack([weights[k] for k in g])

            def values(records, name="margin"):
                return np.array([r[name] for r in records], dtype=float)

            raw = dict(base=values(base), normal=values(trained), **{k: values(trained, k) for k in FORCED})
            aucs = {k: auc_weights(v.reshape(-1, 2), w) for k, v in raw.items()}
            results[key] = dict(
                groups=set(g),
                values=raw,
                aucs=aucs,
                modified=sum(x["codes"] != evidence.EMPTY * 4 for x in trained),
                number=np.array(
                    [
                        r["codes"][2:].count(evidence.EMPTY) - r["codes"][:2].count(evidence.EMPTY)
                        for r in trained
                    ]
                ),
                baseline_valid=sum(x["valid"] for x in base),
                trained_valid=sum(x["valid"] for x in trained),
                different_codes=sum(a["codes"] != b["codes"] for a, b in zip(trained, old, strict=True)),
                old_gap=float(np.abs(raw["normal"] - values(old)).max()),
            )
            by_domain[key] = describe([key])
    for scope, engine, ds in (
        ("core", "table", CORE),
        ("extras", "table", sorted(EXTRA)),
        ("text", "direct", sorted(TEXT_DOMAINS)),
    ):
        summary[scope] = describe([engine + "/" + d for d in ds])
    save_json(OUT / "summary.json", dict(limit=LIMIT, draws=draws, macro=summary, domains=by_domain))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("base", "trained", "summary"))
    p.add_argument("engine", nargs="?", choices=sorted(VERSIONS))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if (a.step == "summary") != (a.engine is None) or a.batch < 1:
        p.error("Choose an engine for inference only, use a positive batch size")
    if a.step == "summary":
        summarize()
    else:
        infer(a.engine, a.step == "trained", a.device, a.batch)
