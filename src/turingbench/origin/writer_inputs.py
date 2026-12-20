"""Generate and privately prepare the unseen Chinese writing study, with a lossless selection audit."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from . import challenge_generate, segments, short_inputs, writing
from . import writer_source as src
from .catalog import RESULTS, load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, write
from .samples_text import eligible

HUMAN = "human"
SIDES = (HUMAN, *MODELS)
MARKERS = ("first", "affect", "sense", "conclusion")
TAG = "archive-writers"
RESULT = RESULTS / "writer"
PUBLIC = src.HOME / "measurements.jsonl.gz"
ANSWERS = src.HOME / "generations.json"


def jobs():
    meta = load_json(src.META)
    if meta["version"] != src.VERSION or meta["inputs"] != sha256(src.INPUTS):
        raise ValueError("Changed writer inputs")
    for r in read(src.INPUTS):
        if (
            r["domain"] not in src.DOMAINS
            or r["year"] >= 2022
            or r["asof"] >= "2022"
            or r["split"] != "external"
            or r["lang"] != "zh"
            or not eligible(r["context"], r["human"])
        ):
            raise ValueError("Bad historical continuation")
        yield r


def comparison(reference, text):
    a, b = src.canonical(reference), src.canonical(text)
    return dict(
        identical=bool(a and a == b),
        reference_present=bool(a and a in b),
        common=SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size,
    )


def terms(s):
    return tuple(writing.TOKEN.findall(s.lower()))


def measure(texts):
    lengths = {k: len(terms(text)) for k, text in texts.items()}
    prefix = {m: min(48, lengths[m], lengths[HUMAN]) for m in MODELS}
    views = {}
    info = {}
    width = min(lengths.values())
    grams = {}
    for k, t in texts.items():
        versions = {}
        data = dict(characters=len(t), units=lengths[k], present=bool(t.strip()))
        if k != HUMAN:
            data.update(comparison(texts[HUMAN], t))
        if data["present"]:
            versions["native"] = t
            for model in MODELS:
                if k in (HUMAN, model) and prefix[model] >= 1:
                    versions["equal-" + model] = writing.prefix(t, prefix[model])
        if width >= 6:
            sample = writing.prefix(t, width)
            rates = writing.features(sample)
            data["matched"] = {key: rates[key] for key in MARKERS}
            grams[k] = list(src.grams(terms(sample), 6))
            if len(grams[k]) != width - 5:
                raise ValueError("Unexpected segment length")
        views[k] = versions
        info[k] = data
    return width, views, info, grams


def reuse(grams):
    """Count only other bylines inside the same domain and generation condition."""
    owners = Counter(g for terms in grams.values() for g in set(terms))
    result = {}
    for c, terms in grams.items():
        result[c] = dict(shared=sum(owners[g] > 1 for g in terms), positions=len(terms))
    return result


def signature():
    return dict(
        inputs=sha256(src.META),
        answers=sha256(ANSWERS),
        measurements=sha256(PUBLIC),
        reader=segments.VERSION,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
    )


def package():
    from .fragments import tokenizer

    start = time.monotonic()
    todo = {r["case"]: r for r in jobs()}
    results = {}
    for m in MODELS:
        results[m] = challenge_generate.read_existing(m, todo, src.GENERATIONS)
        if set(results[m]) != set(todo):
            raise ValueError("Missing writer completions")
    tok = tokenizer()
    measurements = {}
    tasks = {}
    requests = []
    pool = defaultdict(dict)

    def register(domain, query):
        k = segments.key(domain, query)
        tasks[k] = dict(domain=domain, query=query)
        return k

    for case, row in todo.items():
        d = row["domain"]
        texts = {HUMAN: row["human"], **{m: results[m][case]["answer"] for m in MODELS}}
        width, views, info, grams = measure(texts)
        for side in SIDES:
            if side != HUMAN:
                v = results[side][case]
                info[side].update({k: v[k] for k in ("tokens", "input_tokens", "clipped")})
            if width >= 6:
                pool[d, side][case] = grams[side]
            items = {}
            for name, t in views[side].items():
                items[name], _ = short_inputs.record(t, d, tok, register, True)
            requests.append(dict(case=case, y=side, views=items))
        measurements[case] = dict(
            case=case,
            domain=d,
            group=row["group"],
            year=row["year"],
            asof=row["asof"],
            archive=row["archive"],
            width=width,
            sides=info,
        )
    for (d, side), pieces in pool.items():
        for case, hits in reuse(pieces).items():
            measurements[case]["sides"][side]["matched"].update(hits)
    write(PUBLIC, (measurements[k] for k in sorted(measurements)))
    save_json(
        ANSWERS,
        dict(
            models={m: sha256(src.GENERATIONS / (m + ".jsonl")) for m in MODELS},
            measurements=sha256(PUBLIC),
            selection=sha256(src.META),
        ),
    )
    short_inputs.publish_tasks(TAG, src.WORK / TAG, tasks, requests, signature(), start)


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    short_inputs.score(TAG, model, codec, device, batch, src.WORK, RESULT, signature())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["package", "infer"])
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.step == "package":
        package()
    else:
        infer(a.device, a.batch)
