"""Fit weak fragment labels on independent groups. Never export original text or input token IDs."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from .catalog import STUDIES, load_json, matrix, schema, vector
from .common import dump, read, uid, write
from .evidence import LABELS, score
from .fit import FOLDS, REFERENCE, fold, train_model, xy
from .samples_text import eligible
from .segments import INPUT, segment, target
from .writing import TEXT_DOMAINS, features

PRIVATE = Path("work") / "fragments"
CAP = 2000
DEV_CAP = 96
CONTACT = re.compile(
    r"[\w.-]+@[\w.-]+\.\w+|(?:\+?\d[\s-]*){9,}|(?:https?://|www\.)|(?:^|\s)@\w{2,}|\[(?:deleted|removed)\]",
    re.I,
)


def local_check(text):
    return eligible(text) and not CONTACT.search(text)


def pairs(d):
    source = next(s for s, ds in STUDIES.items() if d in ds)
    for r in read(f"work/{source}.jsonl.gz"):
        if r["domain"] == d:
            yield r


def tokenizer():
    root = Path(os.getenv("TB_MODELS", "models")) / "Qwen3-0.6B"
    return Tokenizer.from_file(str(root / "tokenizer.json"))


def labels(d):
    with threadpool_limits(1):
        generate(d)


def generate(d):
    if d not in TEXT_DOMAINS:
        raise ValueError("Expected a writing or dialogue domain")
    tok = tokenizer()
    s = schema(d)
    columns = s["columns"]
    refs = load_json(REFERENCE / f"{d}.json")
    if refs["sha256"] != s["sha256"]:
        raise ValueError("Stale comparison features")
    full = refs["reference"]
    rows = matrix(d, ["train"])
    folds = np.array([fold(r["group"]) for r in rows])
    X, y = xy(rows)
    oof = {}
    for f in range(FOLDS):
        if f not in folds:
            continue
        use = (folds != f).repeat(2)
        oof[f] = train_model(X[use], y[use], list(range(len(columns))), [full["penalty"]])
    raw = [r for r in pairs(d) if r["split"] in ("train", "dev")]
    selected = []
    for split, budget in (("train", CAP), ("dev", DEV_CAP)):
        pool = sorted((q for q in raw if q["split"] == split), key=lambda q: uid("fragment-cap", q["case"]))
        if split == "train":
            pool = [q for q in pool if all(local_check(q[side]) for side in ("human", "ai"))]
        selected.extend(pool[:budget])
    pairs_to_verify = {r["case"]: r for r in matrix(d, ["train", "dev"])}
    public = []
    digest = hashlib.sha256()

    def examples():
        for r in selected:
            train = r["split"] == "train"
            f = fold(r["group"]) if train else None
            ref = oof[f] if train else full
            inputs = []
            targets = []
            effects = []
            rec = pairs_to_verify[r["case"]]
            if rec["split"] != r["split"] or rec["group"] != r["group"]:
                raise ValueError("Raw task grouping does not match training")

            def measure(t):
                return vector(columns, features(t))

            for k, side in enumerate(("human", "ai")):
                if measure(r[side]) != rec["x"][k]:
                    raise ValueError("Mismatch between raw text and held statistics")
                problem = segment(r[side], tok)
                chunks = problem["parts"]
                z = score(ref, measure("".join(chunks)))
                changes = []
                if len(chunks) > 1:
                    for j in range(len(chunks)):
                        without = "".join(v for i, v in enumerate(chunks) if i != j)
                        changes.append(round(z - score(ref, measure(without)), 6))
                inputs.append(problem)
                effects.append(changes)
                targets.append(target(changes) + LABELS[k])
            record = dict(case=r["case"], fold=f, split=r["split"], targets=targets)
            public.append(
                dict(
                    **record,
                    effects=effects,
                    lengths=[[len(t) for t in problem["parts"]] for problem in inputs],
                    clipped=[p["clipped"] for p in inputs],
                )
            )
            payload = dict(**record, inputs=inputs)
            digest.update((dump(payload) + "\n").encode("utf-8"))
            yield payload

    write(PRIVATE / f"{d}.jsonl.gz", examples())
    write(INPUT / f"{d}.jsonl.gz", public)
    print(
        d,
        "pairs",
        len(public),
        "train",
        sum(r["split"] == "train" for r in public),
        "clipped",
        sum(sum(r["clipped"]) for r in public),
        "raw-input-set",
        digest.hexdigest(),
        flush=True,
    )


def valid(d):
    if not (INPUT / f"{d}.jsonl.gz").exists() or not (PRIVATE / f"{d}.jsonl.gz").exists():
        return False
    public = list(read(INPUT / f"{d}.jsonl.gz"))
    local = list(read(PRIVATE / f"{d}.jsonl.gz"))
    return (
        len(public) > 0
        and len(public) == len(local)
        and all(a["case"] == b["case"] and a["targets"] == b["targets"] for a, b in zip(public, local))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    todo = [d for d in a.domains or sorted(TEXT_DOMAINS) if not a.skip_existing or not valid(d)]
    if a.workers == 1:
        for d in todo:
            labels(d)
    elif todo:
        with mp.Pool(a.workers) as pool:
            pool.map(labels, todo, chunksize=1)
