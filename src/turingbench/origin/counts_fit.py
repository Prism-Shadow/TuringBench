"""Cross-fit the count reader's evidence, retaining every training input and target for offline inspection."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from . import counts as c
from .catalog import DOMAINS, load_json, save_json, sha256
from .common import read, write


def limits(values):
    x = np.asarray(values, dtype=float)
    unique = np.unique(x)
    if len(unique) <= 7:
        return unique[1:].tolist()
    cuts = np.quantile(x, [0.2, 0.4, 0.6, 0.8], method="higher").tolist()
    if min(cuts) == unique[0]:
        cuts.append(float(unique[1]))
    return sorted({v for v in cuts if v > unique[0]})


def fit(domain, rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Reference cells require training pairs")
    spec = c.definition(domain)
    xs = np.asarray([r["x"] for r in rows], dtype=np.float64)
    if xs.shape != (len(rows), 2, len(spec["columns"])) or not np.isfinite(xs).all():
        raise ValueError("Measurement mismatch")
    unique, group = np.unique([r["group"] for r in rows], return_inverse=True)
    terms = []
    for j in range(xs.shape[2]):
        x = xs[:, :, j]
        cuts = limits(x)
        if not cuts:
            continue
        classes = np.searchsorted(cuts, x, side="right")
        cells = []
        for i in range(len(cuts) + 1):
            yes = classes == i
            changed = yes[:, 0] != yes[:, 1]
            ai = int((changed & yes[:, 1]).sum())
            human = int((changed & yes[:, 0]).sum())
            independent = len(np.unique(group[changed]))
            if independent > ai + human:
                raise ValueError("Invalid discordant count")
            cells.append([ai, human, independent])
        # Every discordant pair moves from exactly one human-only cell to one model-only cell.
        if sum(a - h for a, h, _ in cells) != 0:
            raise ValueError("Unbalanced cell counts")
        terms.append(dict(column=j, cuts=cuts, cells=cells, span=[float(x.min()), float(x.max())]))
    return dict(
        domain=domain,
        version=c.VERSION,
        pairs=len(rows),
        groups=len(unique),
        columns=spec["columns"],
        terms=terms,
    )


def samples(domain, train, info):
    selected = c.draw(train, "train", c.TRAIN_CAP)
    bins = defaultdict(list)
    for row in selected:
        bins[c.fold(row["group"])].append(row)
    stats = {}
    for i, block in sorted(bins.items()):
        reference = [r for r in train if c.fold(r["group"]) != i]
        if set(r["group"] for r in reference) & {r["group"] for r in block}:
            raise ValueError("Group leakage")
        data = fit(domain, reference)
        stats[str(i)] = dict(reference=len(reference), groups=data["groups"], selected=len(block))
        for r in block:
            for side, vector in enumerate(r["x"]):
                message = c.item(domain, data, vector)
                target = message["reason"] + c.CHOICES[side]
                yield dict(
                    case=r["case"],
                    domain=domain,
                    group=r["group"],
                    fold=i,
                    side=side,
                    cells=message["cells"],
                    prompt=message["prompt"],
                    target=target,
                )
    info.update(folds=stats, selected=len(selected))


def generate(datasets, verify):
    groups = {}
    cases = set()
    for domain in c.NAMES:
        rows = list(c.matrix(domain))
        stats = Counter()
        distinct = defaultdict(set)
        for r in rows:
            if (
                r["case"] in cases
                or r["year"] >= 2022
                or groups.setdefault(r["group"], r["split"]) != r["split"]
                or r["split"] not in ("train", "dev", "cal", "test", "external")
            ):
                raise ValueError("Invalid allocation")
            cases.add(r["case"])
            stats[r["split"]] += 1
            distinct[r["split"]].add(r["group"])
        ref_file = c.path(domain)
        train = [r for r in rows if r["split"] == "train"]
        data = fit(domain, train)
        if verify:
            if data != load_json(ref_file):
                raise ValueError(f"Reference changed for {domain}")
        else:
            save_json(ref_file, data)
        info = dict(
            counts=dict(stats),
            groups={s: len(x) for s, x in distinct.items()},
            terms=len(data["terms"]),
            sample=c.fingerprint(domain, rows),
            reference=sha256(ref_file),
            selected=0,
            development=0,
            folds={},
        )
        if domain in DOMAINS:
            info["development"] = min(c.DEV_CAP, stats["dev"])
            yield from samples(domain, train, info)
        datasets[domain] = info
        print(domain, len(rows), len(train), info["selected"], "pairs", flush=True)


def run(verify=False):
    datasets = {}
    records = generate(datasets, verify)
    if verify:
        for observed, expected in zip(read(c.CORPUS), records, strict=True):
            if observed != expected:
                raise ValueError("Incorrect evidence target")
    else:
        write(c.CORPUS, records)
    pairs = sum(r["selected"] for r in datasets.values())
    dev = sum(r["development"] for r in datasets.values())
    result = dict(
        datasets=datasets,
        version=c.VERSION,
        rows=pairs * 2,
        train_pairs=pairs,
        dev_pairs=dev,
        sha256=sha256(c.CORPUS),
        cap=c.TRAIN_CAP,
        dev_cap=c.DEV_CAP,
        folds=c.FOLDS,
    )
    if verify:
        if load_json(c.INVENTORY) != result:
            raise ValueError("Manifest changed")
    else:
        save_json(c.INVENTORY, result)
    print(pairs, "pairs", dev, "dev", sha256(c.CORPUS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
