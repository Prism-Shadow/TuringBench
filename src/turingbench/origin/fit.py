"""Train domain-specific additive references, one-feature controls and out-of-fold evidence."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .catalog import ARTIFACTS, DATA, DOMAINS, matrix, save_json, schema
from .common import uid, write
from .evidence import LABELS, VERSION, score, table, target

REGULARIZATION = (0.005, 0.03, 0.20, 1.20)
FOLDS = 5
SUPERVISION = DATA / "supervision"
REFERENCE = ARTIFACTS / "reference"


def xy(rows):
    x = np.asarray([v for r in rows for v in r["x"]], dtype=np.float64)
    return x, np.tile([0, 1], len(rows))


def limits(a):
    values = np.unique(a)
    if len(values) < 2:
        return []
    if len(values) <= 12:
        return [float(v) for v in values[1:]]
    q = [0.025, *[i / 10 for i in range(1, 10)], 0.975]
    return [float(v) for v in np.unique(np.quantile(a, q, method="higher")) if v > a.min()]


def bins(train, indices):
    terms = []
    for j in indices:
        a = train[:, j]
        cuts = limits(a)
        if not cuts:
            continue
        b = np.searchsorted(cuts, a, side="right")
        counts = np.stack([np.bincount(b[i::2], minlength=len(cuts) + 1) for i in (0, 1)], axis=1)
        freq = counts.sum(axis=1) / len(a)
        decile = np.minimum(9, np.floor(10 * (np.cumsum(freq) - freq / 2))).astype(int)
        terms.append(
            dict(
                index=j,
                cuts=cuts,
                decile=decile.tolist(),
                support=counts.tolist(),
                span=[float(a.min()), float(a.max())],
            )
        )
    return terms


def design(x, terms):
    start = 0
    idx = []
    for term in terms:
        j, cuts = term["index"], term["cuts"]
        idx.append(np.searchsorted(cuts, x[:, j], side="right") + start)
        start += len(cuts) + 1
    if not idx:
        return None
    col = np.column_stack(idx).ravel()
    return csr_matrix((np.ones(len(col)), col, np.arange(len(x) + 1) * len(terms)), shape=(len(x), start))


def train_model(x, y, indices, reg_list, dev=None):
    terms = bins(x, indices)
    train = design(x, terms)
    if train is None:
        return dict(terms=[], intercept=0.0, pairs=len(y) // 2, penalty=reg_list[0], grid={})
    if dev is not None:
        x_dev, y_dev = dev
        check = design(x_dev, terms)
    results = {}
    best = None
    for c in reg_list:
        m = LogisticRegression(C=c, max_iter=100, solver="newton-cholesky", tol=1e-7).fit(train, y)
        if m.n_iter_.max() >= 100:
            raise RuntimeError("Logistic fit did not converge")
        loss = 0.0
        if dev is not None:
            z = m.decision_function(check)
            loss = float(np.logaddexp(0, z * (1 - 2 * y_dev)).mean())
            results[str(c)] = round(loss, 9)
        if best is None or loss < best[0]:
            best = (loss, c, m)
    _, c, m = best
    offset = float(m.intercept_[0])
    start = 0
    for t in terms:
        stop = start + len(t["cuts"]) + 1
        weights = m.coef_[0, start:stop]
        count = np.asarray(t["support"]).sum(axis=1)
        center = float(weights @ count / len(y))
        t["effect"] = np.round(weights - center, 11).tolist()
        offset += center
        start = stop
    ref = dict(terms=terms, intercept=round(offset, 11), pairs=len(y) // 2, penalty=c, grid=results)
    # Verify the exported standard-library implementation against the fitted sparse estimator.
    np.testing.assert_allclose(
        [score(ref, v) for v in x[:100]], m.decision_function(train[:100]), rtol=0, atol=1e-8
    )
    return ref


def fold(group):
    return int(uid("cross-fit", group)[:10], 16) % FOLDS


def crossfit(rows, indices, c):
    membership = np.asarray([fold(r["group"]) for r in rows])
    counter = Counter(membership)
    if len(counter) < 2:
        raise ValueError("At least two nonempty training folds required")
    x, y = xy(rows)
    for i in range(FOLDS):
        if not counter[i]:
            continue
        mask = (membership != i).repeat(2)
        training = train_model(x[mask], y[mask], indices, [c])
        for j in np.flatnonzero(membership == i):
            r = rows[j]
            prompts = [table(training, v) for v in r["x"]]
            answers = [target(p) + LABELS[k] for k, p in enumerate(prompts)]
            yield dict(case=r["case"], fold=i, inputs=prompts, targets=answers)


def fit(d):
    s = schema(d)
    pairs = matrix(d, ["train", "dev"])
    train = [r for r in pairs if r["split"] == "train"]
    dev = [r for r in pairs if r["split"] == "dev"]
    if not train or not dev:
        raise ValueError(f"Need train and dev data for {d}")
    indices = list(range(len(s["columns"])))
    scale = [] if s["scale"] is None else [s["columns"].index(s["scale"])]
    x, y = xy(train)
    xy_dev = xy(dev)
    ref = train_model(x, y, indices, REGULARIZATION, xy_dev)
    small = train_model(x, y, scale, REGULARIZATION, xy_dev)
    counts = Counter(fold(r["group"]) for r in train)
    info = dict(
        version=VERSION,
        sha256=s["sha256"],
        domain=d,
        reference=ref,
        scale=small,
        folds={str(k): v for k, v in counts.items()},
    )
    print(d, len(train), len(ref["terms"]), ref["penalty"], ref["grid"], flush=True)
    save_json(REFERENCE / f"{d}.json", info)
    write(SUPERVISION / f"{d}.jsonl.gz", crossfit(train, indices, ref["penalty"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*", help="By default fit every completed file")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    with threadpool_limits(1):
        for domain in args.domains or DOMAINS:
            if not args.domains and not (DATA / "schema" / f"{domain}.json").exists():
                continue
            if args.skip_existing and (SUPERVISION / f"{domain}.jsonl.gz").exists():
                continue
            fit(domain)
