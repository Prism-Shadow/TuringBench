"""A single post-hoc spacing intervention on both agencies and all WMT21 systems."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import news_translation as wmt
from . import segments, short_inputs
from . import translation_study as study
from .catalog import load_json, save_json, schema, sha256, vector

NAME = "punctuation-spacing"
WORK = Path("work/news-spacing")
CACHE = wmt.OUT / "spacing"
OUT = wmt.OUT / "spacing.json"
SELECTED = ("capitalmarvel", "ephemeraler", "windfall")
PUNCT = "，。！？；：、（）【】"
SPACE = re.compile(rf" +(?=[{PUNCT}])|(?<=[{PUNCT}]) +")
CLASSES = ("human", "uncertain", "model")


def normalize(text):
    after = SPACE.sub("", text)
    if text.replace(" ", "") != after.replace(" ", "") or SPACE.search(after):
        raise ValueError("Lost more than spacing or non-idempotent edit")
    return after


def signature():
    return dict(
        data=sha256(wmt.INDEX),
        reader=segments.VERSION,
        model=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        experiment="wmt21-spacing-1",
        rule=SPACE.pattern,
    )


def prepare():
    from .fragments import tokenizer

    tok = tokenizer()
    tasks, readings = {}, []
    data = {r["case"]: r for r in wmt.checked()}
    start = time.monotonic()
    cols = schema(wmt.DOMAIN)["columns"]

    def register(domain, prob):
        key = segments.key(domain, prob)
        entry = dict(query=prob, domain=domain)
        if tasks.setdefault(key, entry) != entry:
            raise ValueError("Prompt collision")
        return key

    for c, g, _, outputs in wmt.items():
        r = data.pop(c)
        if r["group"] != g or set(r["outputs"]) != set(outputs):
            raise ValueError("Inconsistent translation versions")
        for k, text in outputs.items():
            revised = normalize(text)
            x0 = vector(cols, wmt.writing.features(text))
            if x0 != r["outputs"][k]["x"]:
                raise ValueError("Different original translation")
            if revised == text:
                continue
            record, x = short_inputs.record(revised, wmt.DOMAIN, tok, register, True)
            record.update(x=x, removed_spaces=len(text) - len(revised))
            readings.append(dict(case=c, y=k, views=dict(revised=record)))
    if data or not tasks or not readings:
        raise ValueError("Invalid edit coverage")
    short_inputs.publish_tasks(NAME, WORK / NAME, tasks, readings, signature(), start)


def infer(device, batch):
    import torch

    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device)
    short_inputs.score(NAME, model, codec, device, batch, WORK, CACHE, signature())


def updates(panel):
    mapping = {}
    counts = np.zeros((len(panel.rows), len(panel.names)), int)
    schema_cols = schema(wmt.DOMAIN)["columns"]
    items = short_inputs.inputs(NAME, CACHE, signature())
    for i, r in enumerate(panel.rows):
        for j, k in enumerate(panel.names):
            key = r["case"], k
            if key not in items:
                continue
            edited = items.pop(key)
            if set(edited) != {"revised"}:
                raise ValueError("Unexpected spacing condition")
            item = edited["revised"]
            old = r["outputs"][k]["x"]
            new = item["x"]
            removed = item["removed_spaces"]
            if (
                len(old) != len(new)
                or type(removed) is not int
                or removed < 1
                or old[schema_cols.index("chars")] - new[schema_cols.index("chars")] != removed
                or old[schema_cols.index("units")] != new[schema_cols.index("units")]
            ):
                raise ValueError("Changed text units")
            counts[i, j] = removed
            mapping[key] = new, item
    if items or not mapping:
        raise ValueError("Unmatched edited input")
    return counts, mapping


def cohorts(panel):
    yield "all", list(range(2, len(panel.names)))
    for label, selected in (("selected", True), ("other", False)):
        yield label, [i for i, name in enumerate(panel.names) if i >= 2 and (name in SELECTED) == selected]


def delta(a, b):
    return dict(before=study.contrast(a), after=study.contrast(b), change=study.contrast(b - a))


def transitions(a, b):
    n = {f"{i}_to_{j}": int(((a == i) & (b == j)).sum()) for i in CLASSES for j in CLASSES}
    if sum(n.values()) != a.size or a.shape != b.shape:
        raise ValueError("Unmatched verdicts")
    return n


def drift(panel, before, after, label, edited_label, counts):
    sample = panel.sample
    dimensions = (sample.n, len(panel.names))
    if any(a.shape != dimensions for a in (before, after, label, edited_label, counts)):
        raise ValueError("Missing versions")
    unchanged = counts == 0
    if not np.array_equal(before[unchanged], after[unchanged]) or not np.array_equal(
        label[unchanged], edited_label[unchanged]
    ):
        raise ValueError("Changed predictions without a change in text")
    selected = list(cohorts(panel))
    groups = [(name, [j]) for j, name in enumerate(panel.names)] + selected
    result = {}
    for k, cols in groups:
        u, v = label[:, cols], edited_label[:, cols]
        p, q = before[:, cols], after[:, cols]
        changed = u != v
        result[k] = dict(
            n=u.size,
            edited=int((counts[:, cols] > 0).sum()),
            spaces=int(counts[:, cols].sum()),
            transitions=transitions(u, v),
            changed=int(changed.sum()),
            opposite=int((changed & (u != "uncertain") & (v != "uncertain")).sum()),
            average=delta(sample.apply(p.mean(axis=1)), sample.apply(q.mean(axis=1))),
            absolute=study.contrast(sample.apply(np.abs(p - q).mean(axis=1))),
            changed_rate=study.contrast(sample.apply(changed.mean(axis=1))),
        )
    auc = {}
    for j, ref in panel.compare:
        # Each AUC is calculated on the same set of articles for both states of the intervention.
        m0, m1 = [np.column_stack([sample.auc(p[:, j], m) for m in p.T[2:]]) for p in (before, after)]
        auc[ref] = {name: delta(m0[:, i], m1[:, i]) for i, name in enumerate(panel.models)}
        for name, cols in selected:
            a = np.asarray(cols) - 2
            auc[ref][name] = delta(m0[:, a].mean(axis=1), m1[:, a].mean(axis=1))
    x = panel.ratings["verified"]
    a, s0 = study.within(before[:, 2:], x[:, 2:])
    b, s1 = study.within(after[:, 2:], x[:, 2:])
    if not np.array_equal(s0, s1):
        raise ValueError("Changed rating denominator")
    ranking = dict(items=int((s0 > 0).sum()), pairs=int(s0.sum()), **delta(sample.apply(a), sample.apply(b)))
    return dict(versions=result, auc=auc, ranking=ranking)


def summary():
    panel = study.Panel(list(wmt.checked()))
    n, overrides = updates(panel)
    base, labels, clip0 = panel.predictions()
    edited, new_labels, clip1 = panel.predictions(overrides)
    original = load_json(wmt.SUMMARY)
    if (
        clip0 != original["clipped"]
        or original["selection"] != sha256(wmt.INDEX)
        or not set(SELECTED) <= set(panel.models)
    ):
        raise ValueError("Mismatched WMT sample")
    results = {}
    for engine, x in base.items():
        data = drift(panel, x, edited[engine], labels[engine], new_labels[engine], n)
        for key in wmt.HUMAN:
            observed = data["auc"][key]["all"]["before"]["estimate"]
            ref = original["scores"][engine]["reference"][key]["macro"]["auc"]["estimate"]
            if abs(observed - ref) > 1e-10:
                raise ValueError("Incorrect initial AUC")
        results[engine] = data
        print(engine, "changed", data["versions"]["all"]["changed"], data["ranking"]["change"], flush=True)
    save_json(
        OUT,
        dict(
            sample=sha256(wmt.INDEX),
            baseline=sha256(wmt.SUMMARY),
            input=sha256(CACHE / (NAME + ".json")),
            items=panel.sample.n,
            groups=panel.sample.g,
            draws=panel.sample.draws,
            original_clipped=clip0,
            revised_clipped=clip1,
            edited=int((n > 0).sum()),
            spaces=int(n.sum()),
            selected=SELECTED,
            scores=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    with threadpool_limits(1):
        if args.stage == "prepare":
            prepare()
        elif args.stage == "infer":
            infer(args.device, args.batch)
        else:
            summary()
