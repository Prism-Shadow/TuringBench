"""Evaluate VLM-produced designs and shot orders on the existing held-out tasks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from . import compare, quality, transfer
from .catalog import RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import read, rng, uid, write
from .evidence import calibrated
from .metrics import grouped_metrics, paired
from .vision_tasks import (
    DOMAINS,
    EDIT,
    GENERATORS,
    GRID,
    HELD,
    PRINT,
    PUBLIC,
    arrange,
    layout_rows,
    order,
    requests,
)

TASKS = {"visual-" + d: d for d in DOMAINS}
LABELS = {
    "pair_order": "中间镜头两两先后同原片一致的比例",
    "sequence": "完整次序同原片一致的比例",
    "adjacent": "有向相邻镜头保留率",
}


def order_scores(ordering):
    n = len(ordering)
    if ordering[0] != 0 or ordering[-1] != n - 1 or sorted(ordering) != list(range(n)):
        raise ValueError("Wrong anchors or duplicate shots")
    return dict(
        pair_order=mean(a < b for a, b in combinations(ordering[1:-1], 2)),
        adjacent=mean(a + 1 == b for a, b in zip(ordering, ordering[1:])),
        sequence=int(ordering == list(range(n))),
    )


def design_grid(layout, choice):
    size, layers, texts = layout
    extent = np.array(size) - np.array([layers[j][0].size for j in texts])
    if choice == "closest":
        old = np.asarray([layers[j][1] for j in texts])
        locs = np.divide(old, extent, out=np.zeros_like(old, dtype=float), where=extent != 0)
        code = np.rint(np.clip(locs, 0, 1) * GRID).astype(int).tolist()
    else:
        code = choice
    if (
        len(code) != len(texts)
        or np.shape(code) != (len(texts), 2)
        or np.min(code) < 0
        or np.max(code) > GRID
    ):
        raise ValueError("Grid out of range")
    return np.rint(np.asarray(code) * extent / GRID).astype(int).tolist()


def place(d, layout, choice):
    from .design import compose
    from .pixels import features

    positions = design_grid(layout, choice) if choice is not None else None
    im, info, ink = compose(*layout, positions)
    background = compose(*layout, background=True)
    diff = np.abs(np.asarray(im.convert("L"), dtype=float) - np.asarray(background.convert("L"), dtype=float))
    info["weak_ink"] = float(((ink > 0) & (diff < 24)).sum() / max((ink > 0).sum(), 1))
    return features(im, d), info


def text_layout(d, r, layout, answers):
    names = schema(d)["columns"]
    original, reference = place(d, layout, None)
    if vector(names, original) != r["x"][0] or any(
        round(v, 7) != r["checks"][k][0] for k, v in reference.items()
    ):
        raise ValueError("Reference layout changed")
    result = {}
    for name, options in answers.items():
        result[name] = []
        for code in options:
            vals, info = place(d, layout, code)
            result[name].append(
                dict(x=vector(names, vals), quality={k: round(v, 7) for k, v in info.items()})
            )
    return result


def reorder(d, r, entry, answers):
    from .motion import features
    from .vision_tasks import source_segments

    seq = source_segments(entry)
    names = schema(d)["columns"]

    def measure(permutation):
        return features([seq[i] for i in permutation], d == "storyboard")

    reference = measure(list(range(len(seq))))
    if vector(names, reference) != r["x"][0]:
        raise ValueError("Reference transitions changed")
    result = {}
    for name, options in answers.items():
        result[name] = []
        for perm in options:
            vals = measure(perm)
            fields = {k: v[1] for k, v in quality.check_pair({"domain": d}, [reference, vals]).items()}
            fields.update(order_scores(perm))
            result[name].append(dict(x=vector(names, vals), quality=fields))
    return result


def trial(record, models):
    d = record["domain"]
    case = record["case"]
    answers, metadata = {}, {}
    n = record["n_shots"] - 2 if d in EDIT else record["n_text"]
    for name, k in models.items():
        answers[name] = []
        metadata[name] = []
        for mode in range(2):
            r = k.pop((case, mode))
            result = arrange(d, r["code"], order(case, n, mode))
            answers[name].append(result)
            metadata[name].append(dict(choices=result, legal=r["valid"], mass=r["mass"]))
    if d in PRINT:
        rand = rng("layout-random", case)
        answers["random"] = [
            [[rand.randint(0, GRID), rand.randint(0, GRID)] for _ in range(n)] for _ in range(2)
        ]
        answers["nearest"] = ["closest"]
    else:
        answers["display"] = [[0] + [k + 1 for k in order(case, n, mode)] + [n + 1] for mode in range(2)]
        answers["reverse"] = [[0] + list(range(n, 0, -1)) + [n + 1]]
        answers["adjacency"] = [record["edl"]]
    return answers, metadata


def package():
    import cv2

    from .vision_generate import existing

    cv2.setNumThreads(1)
    index = {}
    for d in DOMAINS:
        primary = {v["case"]: v for v in matrix(d, HELD)}
        jobs = {(q["case"], q["mode"]): (path, q) for path, q in requests(d)}
        proposals = {g: existing(d, g, jobs) for g in GENERATORS}
        if not all(len(v) == len(jobs) for v in proposals.values()):
            raise ValueError("Missing visual decisions")
        if d in PRINT:
            iterator = layout_rows(set(primary))
        else:
            iterator = ((r, None) for r in read("work/editing.jsonl.gz") if r["case"] in primary)
        output = []
        for record, layout in iterator:
            key = record["case"]
            r = primary.pop(key)
            answers, diagnostics = trial(record, proposals)
            measures = text_layout(d, r, layout, answers) if d in PRINT else reorder(d, r, record, answers)
            if d in EDIT and measures["adjacency"][0]["x"] != r["x"][1]:
                raise ValueError("Changed initial adjacency model")
            output.append(dict(case=key, diagnostics=diagnostics, measurements=measures))
        if primary or any(proposals.values()):
            raise ValueError("Incomplete publication")
        target = PUBLIC / f"{d}.jsonl.gz"
        write(target, sorted(output, key=lambda r: r["case"]))
        index[d] = dict(tasks=len(output), sha256=sha256(target), base=schema(d)["sha256"])
        print("visual", d, len(output), flush=True)
    save_json(PUBLIC / "index.json", index)


def records(d):
    meta = load_json(PUBLIC / "index.json")[d]
    path = PUBLIC / f"{d}.jsonl.gz"
    if meta["sha256"] != sha256(path) or meta["base"] != schema(d)["sha256"]:
        raise ValueError("Changed visual data")
    original = {v["case"]: v for v in matrix(d, HELD)}
    for item in read(path):
        r = original.pop(item["case"])
        target = {k: a for k, (a, b) in r["checks"].items()}
        if d in EDIT:
            target.update({k: 1 for k in LABELS})
        values = item["measurements"]
        if d in PRINT:
            values["layout-ranker"] = [dict(x=r["x"][1], quality={k: b for k, (a, b) in r["checks"].items()})]
        values["human"] = [dict(x=r["x"][0], quality=target)]
        yield dict(
            case=r["case"], group=r["group"], split=r["split"], values=values, diagnostics=item["diagnostics"]
        )
    if original:
        raise ValueError("Missing visual records")


def items(name, raw=False):
    if raw:
        raise ValueError("Text model not applicable")
    for r in records(TASKS[name]):
        for k, versions in sorted(r["values"].items()):
            for i, opt in enumerate(versions):
                yield dict(uid=uid(name, r["case"], k, i), case=r["case"], model=k, index=i, x=opt["x"])


def agreement(domain, outputs):
    left, right = (v["choices"] for v in outputs)
    if domain in EDIT:
        guide = [right.index(j) for j in left]
        return order_scores(guide)["pair_order"]
    return float(np.mean([a == b for a, b in zip(left, right, strict=True)]))


def outcomes(d, rows, split):
    groups = defaultdict(list)
    labels = {**schema(d)["checks"], **LABELS}
    for r in rows:
        for k, vs in r["values"].items():
            if k == "human":
                continue
            for m, h in r["values"]["human"][0]["quality"].items():
                if all(m in v["quality"] for v in vs):
                    value = mean(v["quality"][m] for v in vs)
                    groups[k, m].append((r["group"], h, value))
    for (k, m), q in groups.items():
        signal = paired(*zip(*q), ("visual", d, split, k, m), draws=1000, tests=False)
        yield dict(domain=d, split=split, model=k, lang="zxx", key=m, measure=labels[m], **signal)


def diagnostic(d, rows):
    out = {}
    for gen in GENERATORS:
        jobs = [r["diagnostics"][gen] for r in rows]
        probs = [m for pair in jobs for t in pair for m in t["mass"]]
        valid = [m for pair in jobs for t in pair for m in t["legal"]]
        groups = [r["group"] for r in rows]
        exact = [pair[0]["choices"] == pair[1]["choices"] for pair in jobs]
        matches = [agreement(d, pair) for pair in jobs]
        out[gen] = dict(
            tasks=len(rows),
            groups=len(set(groups)),
            choices=len(probs),
            mean_mass=mean(probs),
            median_mass=float(np.median(probs)),
            legal_top=mean(valid),
            match=mean(matches),
            exact=mean(exact),
        )
    return out


def study(d, rows, engine, pred, cal):
    out = []
    for gen in sorted(rows[0]["values"]):
        if gen == "human":
            continue
        n = len(rows[0]["values"][gen])
        for positions in [list(range(n))] + ([[0], [1]] if n == 2 else []):
            groups = []
            p = []
            for r in rows:
                for pos in positions:
                    groups.extend([r["group"]] * 2)
                    p.extend([pred[r["case"], "human", 0], pred[r["case"], gen, pos]])
            result, _ = grouped_metrics([0, 1] * (len(p) // 2), p, groups, cal, 1000)
            out.append(
                dict(
                    domain=d,
                    split=rows[0]["split"],
                    generator=gen,
                    engine=engine,
                    tasks=len(rows),
                    positions=positions,
                    **result,
                )
            )
    return out


def summary(engines=("reference", "lora")):
    scores, checks, audit = [], [], {}
    for name, d in TASKS.items():
        entries = list(records(d))
        lookups = {}
        jobs = list(items(name))
        for engine in engines:
            signals = transfer.predictions(name, engine, d, jobs)
            cal = transfer.calibration(d, engine)
            lookups[engine] = (
                {
                    (r["case"], r["model"], r["index"]): calibrated(z, cal)
                    for r, z in zip(jobs, signals, strict=True)
                },
                cal,
            )
        for split in HELD:
            rows = [v for v in entries if v["split"] == split]
            if not rows:
                continue
            audit[f"{d}-{split}"] = diagnostic(d, rows)
            checks.extend(outcomes(d, rows, split))
            for engine, (lookup, cal) in lookups.items():
                scores.extend(study(d, rows, engine, lookup, cal))
            print(d, split, len(rows), flush=True)
    compare.export(RESULTS / "visual-outcomes.csv", checks)
    save_json(RESULTS / "visual-scores.json", dict(diagnostics=audit, scores=scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["package", "infer", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--base")
    a = p.parse_args()
    if a.stage == "package":
        package()
    elif a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, TASKS, items)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
