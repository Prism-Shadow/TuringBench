"""Match generations by immutable case key. Audit overlap without using predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .common import SEED, SPLITS, read, summarize, uid, write
from .generate import generator_for
from .samples_text import clean
from .social_zh import norm, tidy
from .writing import SELF, TOKEN, text_language

FILES = ("text", "zh", "social")
HOLDOUT = ("test", "external")
ORDER = {s: i for i, s in enumerate(SPLITS + ("external",))}


def cases():
    return [r for name in FILES for r in read(f"work/{name}-cases.jsonl.gz")]


def overlap(rows, fields=("human", "context")):
    """Find long near-copies with MinHash blocking, then verify normalized edit similarity.

    Process splits from train to external. Never remove a training case on account of
    an evaluation case. Each field is compared with the same field. The prompt itself
    is not an input to the detector. This screen does not guarantee semantic novelty.
    """
    import zlib

    from datasketch import MinHash, MinHashLSH
    from rapidfuzz.fuzz import ratio

    ordered = sorted(rows, key=lambda r: (ORDER[r["split"]], r["case"]))
    reject = {}
    for field in fields:
        exact, values, owners = {}, {}, {}
        lsh = MinHashLSH(num_perm=64, threshold=0.48)
        mh = MinHash(num_perm=64, seed=SEED, hashfunc=zlib.crc32)
        for r in ordered:
            key, split = r["case"], r["split"]
            if key in reject:
                continue
            v = norm(r[field])
            if not v:
                continue
            if v in exact:
                old = exact[v]
                if owners[old] != split:
                    reject[key] = dict(field=field, reason="exact", matched=old, score=100)
                continue
            if len(v) >= 32:
                b = v.encode("utf-32-le")
                mh.clear()
                mh.update_batch([b[i : i + 20] for i in range(0, len(b) - 16, 4)])
                match = max(
                    ((ratio(values[k], v, score_cutoff=92), k) for k in lsh.query(mh) if owners[k] != split),
                    default=(0, None),
                )
                if match[0] >= 92:
                    reject[key] = dict(field=field, reason="near", matched=match[1], score=round(match[0], 3))
                    continue
                lsh.insert(key, mh)
                values[key] = v
            owners[key] = split
            exact[v] = key
        print(field, len(reject), "cumulative exclusions", flush=True)
    return reject


def audit():
    rows = cases()
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Case key collision")
    if len({(r["group"], r["split"]) for r in rows}) != len({r["group"] for r in rows}):
        raise ValueError("Cross-split group detected")
    rejects = overlap(rows)
    write("work/text-exclude.jsonl", (dict(case=k, **v) for k, v in sorted(rejects.items())))
    print(
        Counter((r["domain"], r["split"], rejects[r["case"]]["field"]) for r in rows if r["case"] in rejects)
    )
    summarize([r for r in rows if r["case"] not in rejects])


def index_generated(model):
    out = {}
    for name in FILES:
        path = Path("work") / (model + ("" if name == "text" else "-" + name) + ".jsonl")
        for r in read(path):
            if r["case"] in out or r["model"] != model:
                raise ValueError(f"Unexpected generation in {path}")
            out[r["case"]] = r
    return out


def flags(txt, r):
    return {
        "ai_clipped": bool(r["clipped"]),
        "ai_selfreport": bool(SELF.search(txt)),
        "ai_tokens": r["n_tokens"],
        "prompt": r["prompt_hash"],
    }


def make():
    exclude = {r["case"] for r in read("work/text-exclude.jsonl")}
    cases_all = cases()
    index = {m: index_generated(m) for m in ("q25", "q4", "phi")}
    rows, failures = [], []
    for r in cases_all:
        key = r["case"]
        model = generator_for(r)
        gen = index[model].pop(key)
        alt = index["phi"].pop(key) if r["split"] in HOLDOUT else None
        if key in exclude:
            continue
        transform = tidy if r["source"].startswith("lccc") else clean
        h, a = transform(r["human"]), transform(gen["generated"])
        if not a or not h:
            failures.append(dict(case=key, domain=r["domain"], model=model, reason="empty"))
            continue
        f = flags(a, gen)
        f["same"] = bool(norm(a) and norm(h) == norm(a))
        f["lang_mismatch"] = text_language(a) != r["lang"] and len(TOKEN.findall(a)) >= 8
        r.update(human=h, ai=a, model=model, flags=f)
        if alt:
            b = transform(alt["generated"])
            if b:
                r["variants"] = {"phi": b}
                f["phi_clipped"] = alt["clipped"]
                f["phi_prompt"] = alt["prompt_hash"]
            else:
                failures.append(dict(case=key, domain=r["domain"], model="phi", reason="empty"))
        rows.append(r)
    if any(index.values()):
        raise ValueError("Unmatched generation(s)")
    seen = set()
    for r in rows:
        if r["split"] == "train":
            seen.update(uid("normalized", norm(r[w])) for w in ("human", "ai"))
    for r in rows:
        if r["split"] != "train":
            for k in ("human", "ai"):
                r["flags"][k + "_seen"] = uid("normalized", norm(r[k])) in seen
    write("work/text.jsonl.gz", rows)
    write("work/text-errors.jsonl", failures)
    summarize(rows)
    print("failures", Counter(q["model"] for q in failures))
    print(Counter((r["model"], k) for r in rows for k, v in r["flags"].items() if v is True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["audit", "make"])
    args = p.parse_args()
    {"audit": audit, "make": make}[args.command]()
