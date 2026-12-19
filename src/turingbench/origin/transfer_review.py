"""Apply all refusal rules under source or generator shift. No refitting on these questions."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from . import (
    challenge_eval,
    challenge_pack,
    direct_eval,
    review_metrics,
    segments,
    short_inputs,
    short_study,
    transfer,
    writing,
)
from . import text_transfer as study
from . import transfer_cases as cases
from .catalog import RESULTS, load_json, save_json, sha256
from .classify import artifacts
from .common import read, uid
from .decision import decide
from .evidence import calibrated

CACHE = cases.RESULT / "reader"
WORK = Path("work/transfer-review")
SETTINGS = {**study.ARCHIVES, **{"held-" + d: d for d in sorted(writing.TEXT_DOMAINS)}}


def metadata(name):
    d = SETTINGS[name]
    if name in study.ARCHIVES:
        data = load_json(cases.HOME / "index.json")["archives"][name]
    else:
        data = challenge_eval.data_id(d, "direct")
    return dict(
        data=data,
        adapter=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        reader=segments.VERSION,
        domain=d,
        task="extra-text-v1",
    )


def archives(name, include_raw=False):
    d = SETTINGS[name]
    if name in study.ARCHIVES:
        rows = cases.observations(name)
        text = cases.raw(name) if include_raw else {}
        for r in rows:
            yield dict(r, split="external"), text.get(r["case"]), {}
        return
    private = {}
    if include_raw:
        if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
            raise ValueError("Unexpected generator answers")
        private = {r["case"]: r for r in read(challenge_pack.PRIVATE) if r["domain"] == d}
    rows = challenge_eval.records(d)
    base = {}
    raw = {}
    if include_raw:
        challenge_eval.probabilities(d, "direct", rows)
        base = direct_eval.replay(d)
        raw = {tuple(r["key"]): r for r in read(challenge_eval.CACHE / f"{d}-direct.jsonl.gz")}
    for r in rows:
        c = r["case"]
        views = {"native": r["x"]}
        if r.get("equal"):
            views["equal"] = r["equal"]
        v = dict(case=c, group=r["group"], split=r["split"], views=views)
        text = None
        existing = {}
        if include_raw:
            original = private.pop(c)
            text = {"native": challenge_pack.values(original), "equal": challenge_pack.equal(original)}
            for key, q in views.items():
                for m in q:
                    if key == "native" and m in ("human", "ai"):
                        entry = base[c]["x"][int(m == "ai")]
                    else:
                        entry = raw.pop((c, "x" if key == "native" else key, m))
                    existing[key, m] = entry
        yield v, text, existing
    if raw or private:
        raise ValueError("Unmatched new generator record")


def prepare(name):
    from .fragments import tokenizer

    d = SETTINGS[name]
    tok = tokenizer()
    started = time.monotonic()
    tasks = {}
    out = []

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    for row, texts, existing in archives(name, True):
        c = row["case"]
        entries = defaultdict(dict)
        for view, q in row["views"].items():
            for m, x in sorted(q.items()):
                key = view, m
                reference = existing.get(key)
                v, raw = short_inputs.record(texts[view][m], d, tok, register, True)
                if raw != x:
                    raise ValueError("Transfer measurements do not match source")
                if reference is not None:
                    # Reuse known batch scores, including the original human/AI pair.
                    v.pop("query")
                    v.update(codes=reference["codes"], margin=reference["margin"])
                    if "removed" in reference:
                        v.pop("queries")
                        v["removed"] = reference["removed"]
                entries[m][view] = v
        out.extend(dict(case=c, y=m, views=q) for m, q in entries.items())
    needed = {
        k
        for r in out
        for v in r["views"].values()
        for k in ([v["query"]] if "query" in v else []) + v.get("queries", [])
    }
    todo = {k: tasks[k] for k in needed}
    short_inputs.publish_tasks(name, WORK / name, todo, out, metadata(name), started)


def lora_items(name, raw=False):
    if raw or not name.startswith("new-"):
        raise ValueError("Unexpected transfer request")
    for r in cases.observations(name.removeprefix("new-")):
        for view, values in sorted(r["views"].items()):
            for m, x in sorted(values.items()):
                yield dict(uid=uid("independent", r["case"], view, m), key=(r["case"], view, m), x=x)


def table_predictions(name):
    d = SETTINGS[name]
    cfg = artifacts(d)[2]["lora"]
    if name in study.ARCHIVES:
        q = "new-" + name
        labels = list(lora_items(q))
        margins = transfer.predictions(q, "lora", d, labels)
        pred = {r["key"]: calibrated(z, cfg) for r, z in zip(labels, margins, strict=True)}
    else:
        _, values = challenge_eval.probabilities(d, "lora", challenge_eval.records(d))
        pred = {(c, ("native" if k == "x" else k), m): p for (c, k, m), p in values.items()}
    return cfg, pred


def rows(name):
    d = SETTINGS[name]
    data = short_inputs.inputs(name, CACHE, metadata(name))
    cfg, pred = table_predictions(name)
    for r, _, _ in archives(name):
        c = r["case"]
        scores = {}
        info = {m: data.pop((c, m)) for m in r["views"]["native"]}
        for view, q in r["views"].items():
            scores[view] = {}
            for m in q:
                v = info[m][view]
                p = pred.pop((c, view, m))
                decision = decide(cfg, p, p, v["flags"])[0]
                result = dict(lora=(p, cfg["high"], decision))
                for eng in short_study.ENGINES:
                    result[eng] = short_study.evaluate(eng, d, v)[:3]
                scores[view][m] = result
        yield {**r, "scores": scores}
    if data or pred:
        raise ValueError("Excess cached readings")


def compare_group(pop, draws):
    engines = ("lora", "direct", "review")
    reports = []
    sources = sorted({s for r in pop for s in r["scores"]["native"] if s != "human"})
    for engine in engines:
        h = [r["scores"]["native"]["human"][engine] for r in pop]
        only = [q[-1] for q in h]
        g = [r["group"] for r in pop]
        info, _ = review_metrics.decisions([0] * len(pop), only, g, draws)
        reports.append(
            dict(
                model="human",
                view="native",
                engine=engine,
                n=len(g),
                groups=len(set(g)),
                fpr=sum(p > hi for p, hi, _ in h) / len(h),
                **info,
            )
        )
    for view in ("native", "equal"):
        for model in sources:
            matched = [r for r in pop if model in r["scores"].get(view, {})]
            if not matched:
                continue
            g = [r["group"] for r in matched for _ in (0, 1)]
            y = [0, 1] * len(matched)
            choices = {}
            for engine in engines:
                stats = [r["scores"][view][m][engine] for r in matched for m in ("human", model)]
                p, high, labels = zip(*stats)
                if len(set(high)) != 1:
                    raise ValueError("Mixed thresholds")
                choices[engine] = labels
                results, _ = review_metrics.assess(y, p, g, high[0], labels, draws)
                reports.append(dict(model=model, view=view, engine=engine, **results))
            delta, _ = review_metrics.compare(y, choices["review"], choices["direct"], g, draws)
            reports.append(dict(model=model, view=view, engine="review-minus-direct", **delta))
    return reports


def summary(name, draws=1000):
    populations = defaultdict(list)
    for r in rows(name):
        populations[r["split"]].append(r)
    results = {k: compare_group(v, draws) for k, v in populations.items()}
    save_json(cases.RESULT / "assessment" / (name + ".json"), results)
    for split, output in results.items():
        print(
            name,
            split,
            [
                (
                    r["model"],
                    round(r.get("auc", 0), 3),
                    round(r["issued_fpr"], 3),
                    round(r["issued_tpr"] or 0, 3),
                )
                for r in output
                if r["view"] == "native" and r["engine"] == "review"
            ],
            flush=True,
        )


if __name__ == "__main__":
    import multiprocessing as mp

    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "lora", "direct", "summary"))
    p.add_argument("studies", nargs="*")
    p.add_argument("--base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=3)
    opt = p.parse_args()
    names = opt.studies or sorted(SETTINGS)
    if not set(names) <= set(SETTINGS):
        p.error("Invalid evaluation set")
    if opt.stage == "prepare":
        with mp.Pool(opt.workers) as pool:
            list(pool.imap_unordered(prepare, names))
    elif opt.stage == "summary":
        with threadpool_limits(1):
            for name in names:
                summary(name)
    else:
        import torch

        torch.set_num_threads(4)
        if opt.stage == "lora":
            tasks = {"new-" + s: SETTINGS[s] for s in names if s in study.ARCHIVES}
            transfer.infer("lora", opt.device, opt.batch, opt.base, tasks, lora_items)
        else:
            from .direct import model_for

            model, codec = model_for(opt.device, opt.base)
            for name in names:
                short_inputs.score(name, model, codec, opt.device, opt.batch, WORK, CACHE, metadata(name))
