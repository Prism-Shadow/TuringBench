"""External Chinese opinion shift, using the existing essay reader without re-training or re-calibration."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from itertools import islice
from statistics import mean

from . import counts as c
from . import counts_app, counts_infer, counts_reader, segments, short_inputs, writing
from . import movie_archive as h
from . import movie_comparisons as obs
from .catalog import load_json, save_json, sha256
from .common import read, uid, write

D = h.DOMAIN
TAG = "opinion-text"
SAMPLES = h.HOME / "external.jsonl.gz"
PANELS = h.HOME / "link.jsonl.gz"
FULL = h.OUT / "opinion-counts.jsonl.gz"
META = h.OUT / "opinion-counts.json"
SUMMARY = h.OUT / "detector.json"
DRAWS = 1500
ENGINES = ("review", "counts")
VIEWS = ("native", "equal")


def stamp():
    return dict(
        sample=sha256(SAMPLES),
        links=sha256(PANELS),
        selection=sha256(h.META),
        published=sha256(obs.EXTERNAL),
        generated=sha256(obs.MATCHED),
        reader=segments.VERSION,
        adapter=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        reference=sha256(c.path(D)),
        domain=D,
    )


def package(official_only=False):
    from .fragments import tokenizer
    from .samples_text import clean

    start = time.monotonic()
    obs.public_meta()
    if not official_only:
        obs.controlled_meta()
    tok = tokenizer()
    tasks = {}
    examples = {}
    links = []
    pending = []
    texts = {}
    ref = c.reference(D)

    def register(domain, query):
        k = segments.key(domain, query)
        tasks[k] = dict(domain=domain, query=query)
        return k

    def example(text, case, name, n):
        k = uid("opinion-item", case, name, n)
        t = text if n is None else writing.prefix(text, n)
        if k in examples:
            if texts[k] != t:
                raise ValueError("Two different copies of the same input")
            return k
        q, x = short_inputs.record(t, D, tok, register, True)
        if n is not None and int(q["desc"][0]) != n:
            raise ValueError("Different excerpt budget")
        flags, _ = counts_app.conditions(D, dict(zip(ref["columns"], x, strict=True)), ref, [], t)
        examples[k] = dict(key=k, x=x, flags=flags)
        texts[k] = t
        pending.append(dict(case=k, y="single", views=dict(single=q)))
        return k

    source = (
        (("published", r) for r in obs.sources() if r["prompt"] == "personal")
        if official_only
        else obs.sample_pairs()
    )
    for panel, r in source:
        a, b = clean(r["human"]), clean(r["output"])
        elem = dict(panel=panel, case=r["case"], model=r["model"], group=r["group"], year=r["year"])
        if not a or "<|" in a + b:
            raise ValueError("Unsafe reader input")
        if b:
            elem["native"] = [example(a, r["case"], obs.H, None), example(b, r["case"], r["model"], None)]
            size = min(48, len(writing.TOKEN.findall(a)), len(writing.TOKEN.findall(b)))
            if size:
                elem["equal"] = [example(a, r["case"], obs.H, size), example(b, r["case"], r["model"], size)]
        links.append(elem)
    if official_only:
        print("checked", len(examples), len(tasks), len(links))
        return
    write(SAMPLES, (examples[k] for k in sorted(examples)))
    write(PANELS, links)
    short_inputs.publish_tasks(TAG, h.WORK / TAG, tasks, pending, stamp(), start)


def evidence_requests():
    ref = c.reference(D)
    for row in read(SAMPLES):
        cells = c.clues(ref, row["x"])
        messages = {name: c.generate(D, v) for name, v in c.variants(cells)}
        meta = dict(key=row["key"], input=uid("personal-movie", messages))
        yield meta, messages, False, cells, row["flags"]


def signature():
    return dict(source=stamp(), reader=counts_infer.dependency(D))


def score(engine, device="cuda", batch=None):
    import torch

    torch.set_num_threads(4)
    if engine == "review":
        from .direct import model_for

        model, codec = model_for(device)
        short_inputs.score(TAG, model, codec, device, batch or 48, h.WORK, h.OUT, stamp())
        return
    from .decoder import load_adapter

    sig = signature()
    model, tok = load_adapter(device=device, adapter=c.ADAPTER)
    codec = counts_infer.Chinese(tok)
    seen = iter(evidence_requests())
    stats = Counter()

    def prediction():
        while samples := list(islice(seen, counts_infer.CHUNK)):
            found = counts_infer.batch_scores(model, codec, samples, device, batch or 24, 1)
            for pred, (key, messages, *_) in zip(found, samples, strict=True):
                counts_infer.validate(pred, key, messages, False)
                stats.update(items=1, prompts=len(messages))
                yield pred
            print("movie reader", stats, flush=True)

    write(FULL, prediction())
    save_json(META, dict(sha256=sha256(FULL), stats=stats, device=device, batch=batch or 24, signature=sig))


def lookup():
    from . import short_study

    cached = short_inputs.inputs(TAG, h.OUT, stamp())
    manifest = load_json(META)
    if manifest["sha256"] != sha256(FULL) or manifest["signature"] != signature():
        raise ValueError("Unknown count predictions")
    ref, params, _ = counts_reader.resources(D)
    cal = params["parameters"]["chinese"]
    out = {}
    index = ref["columns"].index("units")
    for raw, req, sample in zip(read(FULL), evidence_requests(), read(SAMPLES), strict=True):
        key, messages, _, cells, flags = req
        counts_infer.validate(raw, key, messages, False)
        k = sample["key"]
        if k in out or k != key["key"]:
            raise ValueError("Inconsistent key")
        item = cached.pop((k, "single"))["single"]
        units = item["desc"][0]
        if units != sample["x"][index]:
            raise ValueError("The detectors did not observe the same unit count")
        p, _, label, _ = short_study.evaluate("review", D, item)
        obs_item = counts_reader.observed(cells, raw["output"])["chinese"]
        count = counts_reader.decide(obs_item, cal, 0.5, flags)
        out[k] = dict(review=(p, label), counts=(count["p"], count["direction"]), units=units)
    if cached or manifest["stats"]["items"] != len(out):
        raise ValueError("Unpaired reader prediction")
    return out


def subjects():
    scores = lookup()
    obs.controlled_meta()
    obs.public_meta()
    expected = {
        (r["case"], r["model"]): ("published", r["group"], r["year"])
        for r in read(obs.OPEN)
        if r["prompt"] == "personal"
    }
    expected.update(
        {
            (detail["case"], m): ("controlled", r["group"], detail["year"])
            for r in read(obs.CONTROLLED)
            for detail in r["reviews"]
            for m in obs.MODELS
        }
    )
    seen = set()
    output = defaultdict(list)
    for r in read(PANELS):
        case, m = r["case"], r["model"]
        if expected.pop((case, m)) != (r["panel"], r["group"], r["year"]) or r["year"] >= 2022:
            raise ValueError("Changed blind test panel")
        for view in VIEWS:
            if view not in r:
                continue
            a, b = r[view]
            if view == "equal":
                n = min(48, *(scores[k]["units"] for k in r["native"]))
                if n != scores[a]["units"] or n != scores[b]["units"]:
                    raise ValueError("Unmatched reading")
            else:
                n = None
            for k, y in ((a, obs.H), (b, m)):
                if k != uid("opinion-item", case, y, n):
                    raise ValueError("Swapped blind reading")
            seen.update((a, b))
            output[r["panel"], m, view].append((case, r["group"], scores[a], scores[b]))
    if expected or seen != set(scores):
        raise ValueError("Unlinked result")
    return output


def measure(links, engine):
    from . import review_metrics

    scores = [r[engine] for _, _, a, b in links for r in (a, b)]
    group = [g for _, g, _, _ in links for _ in range(2)]
    p, choice = zip(*scores, strict=True)
    result, _ = review_metrics.assess([0, 1] * len(links), p, group, 0.8, choice, DRAWS)
    # Only count actual decisions, never threshold-only hypothetical flags.
    fields = (
        "auc",
        "brier",
        "ece",
        "mean_human",
        "mean_model",
        "issued_fpr",
        "issued_tpr",
        "coverage",
        "model_as_human",
    )
    summary = {k: result[k] for k in fields}
    summary.update(
        pairs=len(links),
        groups=len(set(group)),
        human=Counter(choice[::2]),
        model=Counter(choice[1::2]),
        within_pair=mean(float(a < b) + 0.5 * (a == b) for a, b in zip(p[::2], p[1::2], strict=True)),
        auc_interval=result["interval"]["auc"],
        brier_interval=result["interval"]["brier"],
    )
    return summary


def summary():
    panel = subjects()
    study = {}
    for name, models in (("published", h.SOURCES), ("controlled", obs.MODELS)):
        report = {}
        for m in models:
            rows = {view: panel[name, m, view] for view in VIEWS}
            metrics = {view: {engine: measure(v, engine) for engine in ENGINES} for view, v in rows.items()}
            if len(rows["native"]) != len(rows["equal"]):
                matched = {r[0] for r in rows["equal"]}
                metrics["native_same"] = {
                    engine: measure([r for r in rows["native"] if r[0] in matched], engine)
                    for engine in ENGINES
                }
            report[m] = metrics
        keys = (
            "auc",
            "brier",
            "ece",
            "issued_fpr",
            "issued_tpr",
            "model_as_human",
            "coverage",
            "within_pair",
        )
        macro = {
            v: {s: {k: mean(report[m][v][s][k] for m in models) for k in keys} for s in ENGINES}
            for v in VIEWS
        }
        study[name] = dict(
            systems=report,
            equal_systems=macro,
            groups=len({r[1] for m in models for r in panel[name, m, "native"]}),
            unique_cases=len({r[0] for m in models for r in panel[name, m, "native"]}),
        )
    save_json(SUMMARY, dict(domain=D, draws=DRAWS, panels=study))
    for k, s in study.items():
        print(k, s["unique_cases"], s["equal_systems"]["native"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("package", "preflight", *ENGINES, "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int)
    opt = p.parse_args()
    if opt.command in ("package", "preflight"):
        package(opt.command == "preflight")
    elif opt.command == "summary":
        summary()
    else:
        score(opt.command, opt.device, opt.batch)
