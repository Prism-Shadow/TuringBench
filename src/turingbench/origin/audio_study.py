"""What changes voice flags for archival real recordings? Paired speaker-level diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import mean

import numpy as np

from . import audio_inputs as controls
from . import transfer
from . import voice_archive as arc
from . import voice_inputs as original
from . import voice_study as voice
from .catalog import RESULTS, load_json, save_json
from .classify import artifacts
from .common import uid
from .decision import decide, sample_flags
from .evidence import calibrated, score, table
from .metrics import interval, paired, weights

TAG = "voice-controls"
D = "speech"
OUT = RESULTS / "voice-controls.json"
DRAWS = 2000
KEYS = (*controls.CONDITIONS, "narrow", controls.MANIPULATION)


def index(subjects):
    """Bind all unique visible input tables to one margin each, even between conditions."""
    ref = artifacts(D)[1]
    keys = set()
    examples = []
    lookup = {}
    for r in subjects:
        for key in KEYS:
            x = r["x"][key]
            problem = table(ref, x)
            code = uid(TAG, problem)
            if code not in keys:
                keys.add(code)
                examples.append(dict(uid=code, x=x))
            lookup[r["case"], key] = code
    if len(lookup) != len(subjects) * len(KEYS):
        raise ValueError("Non-unique material")
    return examples, lookup


def queries(name, raw=False):
    if name != TAG or raw:
        raise ValueError("Only the published voice conditions can be scored")
    history = list(original.rows())
    return index(list(controls.rows(history)))[0]


def scores(subjects, engine, examples, lookup):
    s, ref, config, _ = artifacts(D)
    cal = config[engine]
    if engine == "lora":
        predicted = transfer.predictions(TAG, engine, D, examples)
        cache = {r["uid"]: v for r, v in zip(examples, predicted, strict=True)}
    elif engine != "reference":
        raise ValueError("Unexpected engine")
    by = {}
    for k in KEYS:
        entries = []
        for r in subjects:
            x = r["x"][k]
            margin = score(ref, x) if engine == "reference" else cache[lookup[r["case"], k]]
            prob = calibrated(margin, cal)
            verdict = decide(cal, prob, prob, sample_flags(x, s, ref))[0]
            entries.append((prob, verdict))
        by[k] = entries
    return by


def compare(x, y, groups, draws):
    out = paired(groups, x, y, "pcm-real", draws, tests=False)
    return dict(
        before=out["human"],
        after=out["ai"],
        delta=out["diff"],
        interval=out.get("interval"),
        speaker_average_delta=out["group_mean"],
    )


def change(x, y, groups, draws):
    return dict(
        added=int(sum((x == 0) & (y == 1))),
        removed=int(sum((x == 1) & (y == 0))),
        **compare(x, y, groups, draws),
    )


def effects(groups, by, draws):
    summaries = {}
    flags = {}
    for k, items in by.items():
        votes = Counter(x[1] for x in items)
        flags[k] = np.asarray([x[1] == "model" for x in items], dtype=int)
        summaries[k] = dict(
            alerts=votes["model"],
            uncertain=votes["uncertain"],
            human=votes["human"],
            mean_probability=mean(x[0] for x in items),
            fpr=float(flags[k].mean()),
        )
    contrast = {}
    for pos, field in enumerate(controls.SWITCHES):
        pairs = [(k, k[:pos] + "1" + k[pos + 1 :]) for k in controls.CONDITIONS if k[pos] == "0"]
        differences = [dict(start=a, end=b, **change(flags[a], flags[b], groups, draws)) for a, b in pairs]
        before = np.mean([flags[a] for a, b in pairs], axis=0)
        after = np.mean([flags[b] for a, b in pairs], axis=0)
        contrast[field] = dict(pairs=differences, average=compare(before, after, groups, draws))
    extra = [
        dict(start=a, end=b, **change(flags[a], flags[b], groups, draws))
        for a, b in (("000", "111"), ("111", controls.MANIPULATION), ("111", "narrow"))
    ]
    return dict(conditions=summaries, contrasts=contrast, extra=extra)


def concordance(groups, reference, model, draws):
    a = np.asarray(reference)
    b = np.asarray(model)
    if len(groups) != len(a) or len(a) != len(b):
        raise ValueError("Lost a matched spoken phrase")
    ranked = (b > a).astype(float) + 0.5 * (b == a)
    keys, who = np.unique(groups, return_inverse=True)
    g = len(keys)
    counts = np.bincount(who)
    totals = np.bincount(who, weights=ranked)
    speakers = totals / counts
    sims = np.concatenate(
        [
            np.column_stack((w @ totals / (w @ counts), w @ speakers / g))
            for w in weights(g, draws, "same-utterance")
        ]
    )
    return dict(
        pairs=len(a),
        speakers=g,
        ties=int(sum(b == a)),
        utterance_mean=float(ranked.mean()),
        interval=interval(sims[:, 0]),
        speaker_mean=float(speakers.mean()),
        speaker_interval=interval(sims[:, 1]),
    )


def repeat(history, engine, by, draws):
    groups = [r["group"] for r in history]
    results = {}
    for key, view in controls.ORIGINALS.items():
        name = "voice-" + view
        batch = list(voice.entries(history, name))
        margins = transfer.predictions(name, engine, D, batch)
        _, originals = voice.calibrated_records(batch, margins, engine)
        values = {m: [originals[r["case"], m][0] for r in history] for m in arc.SYSTEMS}
        choices = [originals[r["case"], "gt"][1] for r in history]
        diff = [abs(ref - x[0]) for ref, x in zip(values["gt"], by[key], strict=True)]
        results[key] = dict(
            changed=sum(t != x[1] for t, x in zip(choices, by[key], strict=True)),
            max_probability_change=max(diff),
            mean_absolute_change=mean(diff),
            previous_errors=choices.count("model"),
            within_phrase={m: concordance(groups, values["gt"], values[m], draws) for m in arc.MODELS},
        )
    return results


def main(draws=DRAWS):
    history = list(original.rows())
    subjects = list(controls.rows(history))
    groups = [r["group"] for r in history]
    examples, lookup = index(subjects)
    ix = original.columns().index(controls.TARGET)
    exact = {
        k: dict(mean=mean(r["x"][k][ix] for r in subjects), positive=sum(r["x"][k][ix] > 0 for r in subjects))
        for k in KEYS
    }
    report = dict(
        inputs=load_json(controls.META),
        draws=draws,
        groups=len(set(groups)),
        tables=len(examples),
        exact_zero=exact,
        results={},
    )
    for engine in ("reference", "lora"):
        by = scores(subjects, engine, examples, lookup)
        comp = effects(groups, by, draws)
        comp["previous"] = repeat(history, engine, by, draws)
        report["results"][engine] = comp
    save_json(OUT, report)
    print(len(history), len(examples), report["groups"], "human audio controls", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", default=64, type=int)
    a = p.parse_args()
    if a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, {TAG: D}, queries)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            main()
