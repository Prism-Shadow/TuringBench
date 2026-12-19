"""Estimate domain routing accuracy separately from the conditional source probability."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .catalog import DATA, IMAGES, RESULTS, matrix, save_json, schema, vector
from .common import RAW, SEED, read, write
from .routes import HASH_SIZE, MIN_CONFIDENCE, ROUTES, sparse_text
from .writing import TEXT_DOMAINS


def photo_block(job):
    import cv2
    import pyarrow.parquet as pq

    from .pixels import features

    cv2.setNumThreads(1)
    path, wanted, columns = job
    rows = []
    for batch in pq.ParquetFile(RAW / path).iter_batches(
        batch_size=16, columns=["source_real_id", "generator", "image"]
    ):
        for r in batch.to_pylist():
            ref = wanted.get((str(r["source_real_id"]), r["generator"]))
            if ref is not None:
                rows.append((*ref, vector(columns, features(r["image"], "poster"))))
    return rows


def photo_inputs(workers):
    """Use the same image representation at routing time, whatever the unknown class."""
    columns = schema("poster")["columns"]
    jobs = defaultdict(dict)
    for r in read("work/paired.jsonl.gz"):
        jobs[r["source"]][r["locator"], "real"] = (r["case"], 0)
        jobs[r["ai_source"]][r["locator"], r["model"]] = (r["case"], 1)
    out = defaultdict(dict)
    with mp.Pool(workers) as pool:
        for i, chunk in enumerate(
            pool.imap_unordered(photo_block, [(k, v, columns) for k, v in jobs.items()])
        ):
            for key, side, vec in chunk:
                out[key][side] = vec
            if i % 50 == 0:
                print(i, len(jobs), flush=True)
    if len(out) != sum(schema("photo")["counts"].values()):
        raise ValueError("Incomplete photo inventory for domain routing")
    write(DATA / "photo-routing.jsonl.gz", (dict(case=k, x=[v[0], v[1]]) for k, v in sorted(out.items())))


def text_matrix():
    import array

    labels = []
    indices = array.array("i")
    values = array.array("f")
    offsets = array.array("i", [0])
    for study in ("text", "abstracts", "qa-cases"):
        for r in read(f"work/{study}.jsonl.gz"):
            for side in ("human", "ai"):
                x = sparse_text(r[side])
                indices.extend(x.keys())
                values.extend(x.values())
                offsets.append(len(values))
                labels.append((r["domain"], r["case"], r["split"], side))
        print(study, len(labels), len(values), flush=True)
    x = csr_matrix(
        (
            np.frombuffer(values, np.float32),
            np.frombuffer(indices, np.int32),
            np.frombuffer(offsets, np.int32),
        ),
        shape=(len(labels), HASH_SIZE),
    )
    x.sort_indices()
    return labels, x


def image_matrix():
    photos = {r["case"]: r["x"] for r in read(DATA / "photo-routing.jsonl.gz")}
    records = []
    features = []
    for d in sorted(IMAGES - {"photo-32"}):
        s = schema(d)
        if d != "photo" and s["columns"] != schema("poster")["columns"]:
            raise ValueError("Different visual representations")
        for r in matrix(d):
            pair = photos[r["case"]] if d == "photo" else r["x"]
            for i, k in enumerate(("human", "ai")):
                records.append((d, r["case"], r["split"], k))
                features.append(pair[i])
    return records, np.asarray(features, dtype=float)


def balanced(y):
    freq = np.bincount(y)
    return len(y) / len(freq) / freq[y]


def fit(kind):
    labels, x = (text_matrix if kind == "text" else image_matrix)()
    domains = sorted({a[0] for a in labels})
    y = np.array([domains.index(q[0]) for q in labels])
    split = np.array([r[2] for r in labels])
    training, dev, cal = [split == k for k in ("train", "dev", "cal")]
    cfg = {"domains": domains, "kind": kind, "confidence": MIN_CONFIDENCE}
    ROUTES.mkdir(exist_ok=True, parents=True)
    if kind == "image":
        scaler = StandardScaler().fit(x[training])
        x = scaler.transform(x)
        cfg.update(columns=schema("poster")["columns"], mean=scaler.mean_.tolist(), sd=scaler.scale_.tolist())
        candidates = [
            LogisticRegression(C=c, solver="lbfgs", max_iter=1500, class_weight="balanced")
            for c in (0.01, 0.1, 1.0)
        ]
    else:
        if set(domains) != TEXT_DOMAINS:
            raise ValueError("Incomplete domain coverage")
        candidates = [
            SGDClassifier(
                loss="log_loss",
                average=True,
                alpha=a,
                random_state=SEED,
                class_weight="balanced",
                max_iter=12,
                tol=None,
            )
            for a in (1e-5, 4e-6)
        ]
    best = -1.0
    for estimator in candidates:
        estimator.fit(x[training], y[training])
        acc = float(np.mean((estimator.predict(x[dev]) == y[dev]) * balanced(y[dev])))
        print(kind, "balanced dev", acc, flush=True)
        if acc > best:
            chosen = estimator
            best = acc
    cfg["dev_balanced_accuracy"] = best
    if kind == "text":
        weights = chosen.coef_.astype(np.float16)
        np.save(ROUTES / "text.npy", weights, allow_pickle=False)
        logits = x @ weights.astype(np.float32).T + chosen.intercept_
    else:
        cfg["weights"] = chosen.coef_.tolist()
        logits = chosen.decision_function(x)
    cfg["intercept"] = chosen.intercept_.tolist()
    z = logits[cal]
    truth = y[cal]
    w = balanced(truth)

    def loss(scale):
        adjusted = z * scale
        return np.mean(w * (logsumexp(adjusted, axis=1) - adjusted[np.arange(len(z)), truth]))

    cfg["scale"] = float(minimize_scalar(loss, method="bounded", bounds=(0.01, 10.0)).x)
    save_json(ROUTES / f"{kind}.json", cfg)
    probs = softmax(logits * cfg["scale"], axis=1)
    report = []
    test = []
    for stage in ("test", "external"):
        for j, d in enumerate(domains):
            sel = (split == stage) & (y == j)
            if not sel.any():
                continue
            p = probs[sel]
            correct = p.argmax(axis=1) == j
            confident = p.max(axis=1) >= MIN_CONFIDENCE
            report.append(
                dict(
                    split=stage,
                    domain=d,
                    n=len(p),
                    accuracy=float(correct.mean()),
                    coverage=float(confident.mean()),
                    confident_accuracy=float(correct[confident].mean()) if confident.any() else None,
                    confusion=dict(Counter(domains[c] for c in p.argmax(axis=1))),
                )
            )
            for i in np.flatnonzero(sel):
                top = int(probs[i].argmax())
                test.append(
                    dict(
                        case=labels[i][1],
                        side=labels[i][3],
                        domain=d,
                        split=stage,
                        predicted=domains[top],
                        confidence=round(float(probs[i, top]), 7),
                    )
                )
    write(RESULTS / f"routing-{kind}.jsonl.gz", test)
    save_json(RESULTS / f"routing-{kind}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["photo-inputs", "image", "text"])
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    with threadpool_limits(1):
        if a.mode == "photo-inputs":
            photo_inputs(a.workers)
        else:
            fit(a.mode)
