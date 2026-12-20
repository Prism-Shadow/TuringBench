"""Independent, descriptive topic check. These embeddings are never used by the detector."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
from core import (
    OUT,
    SOURCES,
    TASKS,
    WORK,
    dump,
    index,
    load,
    read,
    require,
    save,
    save_rows,
    sha,
    weights,
)
from corpus import DOCS, PAIRS
from generation import CONTROLS, approved, session_records

CACHE = WORK / "topic_vectors.npz"
REV = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
RESULTS = OUT / "results"


def current_texts(unfinished):
    src = index(SOURCES)
    cards = index(TASKS)
    content = {sha(t["topic"]): t["topic"] for t in cards.values()}
    if unfinished:
        content.update({r["sha256"]: r["text"] for r in src.values()})
        drafts = list(approved(CONTROLS).values()) + list(session_records(src, cards))
    else:
        drafts = read(DOCS)
    for x in drafts:
        content[x["text_sha256"]] = x["text"]
    return content


def read_cache():
    if not CACHE.exists():
        return {}
    with np.load(CACHE, allow_pickle=False) as v:
        require(str(v["revision"][0]) == REV, "LaBSE revision changed")
        return dict(zip(v["ids"].tolist(), v["embeddings"]))


def store_cache(v):
    dest = CACHE.with_suffix(".partial.npz")
    ks = sorted(v)
    np.savez(dest, revision=np.array([REV]), ids=np.array(ks), embeddings=np.stack([v[k] for k in ks]))
    dest.replace(CACHE)


def compute(content, batch, threads):
    vectors = read_cache()
    todo = sorted(k for k in content if k not in vectors)
    print("topic texts", len(content), "not cached", len(todo), flush=True)
    if not todo:
        return vectors
    import torch

    torch.set_num_threads(threads)
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    p = weights("LaBSE")
    require(load(p / "meta.json")["sha"] == REV, "LaBSE revision")
    require(load(p / "1_Pooling/config.json")["pooling_mode_cls_token"], "Unexpected pooling")
    require(load(p / "2_Dense/config.json")["activation_function"].endswith("Tanh"), "Unexpected activation")
    token = AutoTokenizer.from_pretrained(p, local_files_only=True)
    model = AutoModel.from_pretrained(p, dtype=torch.float32, local_files_only=True).eval()
    params = load_file(p / "2_Dense/model.safetensors", device="cpu")
    encoded = token(
        [content[k] for k in todo],
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        verbose=False,
    ).input_ids
    jobs = []
    lengths = {}
    for k, ids in zip(todo, encoded):
        # Up to three equally spaced 224-token windows from each body. The topic card is always separate.
        n = len(ids)
        width = 224
        starts = [0] if n <= width else [0, n - width] if n < width * 2 else [0, (n - width) // 2, n - width]
        lengths[k] = len(starts)
        for a in starts:
            jobs.append((k, [token.cls_token_id, *ids[a : a + width], token.sep_token_id]))
    jobs.sort(key=lambda x: len(x[1]))
    accum = defaultdict(list)
    print("CPU topic windows", len(jobs), "batch", batch, "threads", threads, flush=True)
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(jobs), batch):
            seq = jobs[i : i + batch]
            n = max(len(x[1]) for x in seq)
            ids = torch.tensor([t + [token.pad_token_id] * (n - len(t)) for k, t in seq])
            mask = ids.ne(token.pad_token_id).long()
            out = model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            dense = torch.nn.functional.linear(out, params["linear.weight"], params["linear.bias"]).tanh()
            feats = torch.nn.functional.normalize(dense, dim=-1).numpy()
            for (k, t), vec in zip(seq, feats):
                accum[k].append(vec)
                if len(accum[k]) == lengths[k]:
                    v = np.mean(accum.pop(k), axis=0)
                    vectors[k] = v / np.linalg.norm(v)
            if (i // batch) % 32 == 0:
                store_cache(vectors)
                print(
                    "windows",
                    i + len(seq),
                    "/",
                    len(jobs),
                    "stored",
                    len(vectors),
                    "elapsed",
                    round(time.monotonic() - start),
                    flush=True,
                )
    require(not accum, "partial vectors")
    store_cache(vectors)
    return vectors


def rank(scores, i):
    hits = scores[i]
    others = np.concatenate((scores[:i], scores[i + 1 :]))
    pct = float(np.mean((hits > others) + 0.5 * (hits == others)))
    return dict(
        similarity=round(float(hits), 5),
        median_other=round(float(np.median(others)), 5),
        percentile=round(pct, 5),
    )


def summarize(vectors, extra=False):
    tasks = index(TASKS)
    docs = index(DOCS)
    destination = RESULTS
    pairs = PAIRS
    if extra:
        destination = OUT / "supplement"
        docs.update(index(destination / "documents.jsonl.gz"))
        pairs = destination / "pairs.jsonl"
    pools = defaultdict(list)
    for sid, r in docs.items():
        if not r["y"]:
            pools[r["domain"]].append(r)
    refs = {}
    for key, items in pools.items():
        human = np.stack([vectors[x["text_sha256"]] for x in items])
        topic = np.stack([vectors[sha(tasks[x["source_id"]]["topic"])] for x in items])
        refs[key] = (human, topic, {x["source_id"]: i for i, x in enumerate(items)})
    stats = []
    for pair in read(pairs):
        human, topic, lookup = refs[pair["domain"]]
        i = lookup[pair["source_id"]]
        b = vectors[docs[pair["ai_id"]]["text_sha256"]]
        ah = rank(human @ b, i)
        at = rank(topic @ b, i)
        ht = rank(topic @ human[i], i)
        stats.append(
            dict(
                id=pair["id"],
                source_id=pair["source_id"],
                split=pair["split"],
                domain=pair["domain"],
                track=pair["track"],
                pool_size=len(lookup),
                article_to_historical=ah,
                article_to_topic=at,
                historical_to_topic=ht,
                review=bool(ah["percentile"] < 0.10 or at["percentile"] < 0.10 or ht["percentile"] < 0.10),
            )
        )
    groups = {}
    for key in ["all", "test", "astra", "transfer", "control", "revision", *sorted(pools)]:
        sub = [s for s in stats if key in ("all", s["track"], s["domain"], s["split"])]
        if not sub:
            continue
        groups[key] = dict(
            pairs=len(sub),
            flagged=sum(x["review"] for x in sub),
            **{
                k: dict(
                    median_percentile=round(float(np.median([r[k]["percentile"] for r in sub])), 5),
                    above_median=sum(r[k]["percentile"] > 0.5 for r in sub),
                )
                for k in ("article_to_historical", "article_to_topic", "historical_to_topic")
            },
        )
    save_rows(destination / "topic_pairs.jsonl", stats)
    meta = dict(
        model="LaBSE",
        revision=REV,
        usage="Post hoc topical consistency check only. Never used for filtering, training, calibration or selection.",
        window_tokens=224,
        max_windows=3,
        negative_pool="all other historical articles or topic cards in the same genre",
        review="Bottom decile on at least one of three similarity rankings. Requires inspection, not a quality label.",
        groups=groups,
    )
    save(destination / "topic_audit.json", meta)
    print("topics", dump(groups["all"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--warm", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    content = current_texts(a.warm)
    if a.extra:
        content.update({r["text_sha256"]: r["text"] for r in read(OUT / "supplement/documents.jsonl.gz")})
    vectors = compute(content, a.batch, a.threads)
    if not a.warm:
        summarize(vectors, a.extra)
