"""Two independent CPU comparisons with the same training passages as the direct text adapter."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import form_score as score
from . import segments, writing
from .catalog import ARTIFACTS, load_json, matrix, save_json, sha256
from .common import read, write
from .metrics import calibrate


def vocabulary(train, kind):
    """Document count sets idf. The eligibility filter counts each group at most once."""
    df = Counter()
    group_df = Counter()
    grouped = defaultdict(list)
    for group, text in train:
        grouped[group].append(text)
    for texts in grouped.values():
        seen = set()
        for text in texts:
            present = score.counts(text, kind).keys()
            df.update(present)
            seen.update(present)
        group_df.update(seen)
    terms = [s for s, n in group_df.items() if n >= score.MIN_GROUPS]
    terms.sort(key=lambda s: (-df[s], s))
    return {s: 1 + math.log((1 + len(train)) / (1 + df[s])) for s in terms[: score.MAX_TERMS]}


def design(kind, vocab, texts):
    """Only integer positions and lengths remain in the sparse design."""
    idx = {k: i for i, k in enumerate(vocab)}
    indices, data, starts = [], [], [0]
    for text in texts:
        terms = score.components(text, kind, vocab)
        indices.extend(idx[k] for k in terms)
        data.extend(terms.values())
        starts.append(len(indices))
    x = csr_matrix((data, indices, starts), shape=(len(texts), len(idx)), dtype=np.float64)
    x.sort_indices()
    return x


def labels(n):
    if not n or n % 2:
        raise ValueError("Only paired input is allowed")
    return np.arange(n) % 2


def fit(x):
    y = labels(x.shape[0])

    def objective(params):
        coef = params[1:]
        z = params[0] + x @ coef
        error = expit(z) - y
        loss = np.logaddexp(0, (1 - 2 * y) * z).sum() + coef @ coef / 8
        return loss, np.r_[error.sum(), x.T @ error + coef / 4]

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500, "maxls": 40},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, dict(
        iterations=result.nit, value=float(result.fun), gradient=float(abs(result.jac).max())
    )


def train_text(d):
    from .fragments import PRIVATE

    info = load_json(ARTIFACTS / "training-direct.json")["data"][d]
    source = PRIVATE / f"{d}.jsonl.gz"
    if (
        sha256(source) != info["input_set_sha256"]
        or sha256(segments.INPUT / source.name) != info["supervision_sha256"]
    ):
        raise ValueError("Direct reader training inputs changed")
    groups = {r["case"]: r["group"] for r in matrix(d, ["train"])}
    train = []
    for r in read(source):
        if r["split"] != "train":
            continue
        g = groups.pop(r["case"])
        h, m = r["inputs"]
        train.extend((g, "".join(q["parts"])) for q in (h, m))
    if len(train) != 2 * info["train_pairs"]:
        raise ValueError("Unexpected number of training pairs")
    return train, info


def truncate(text, tok):
    return "".join(segments.segment(text, tok)["parts"])


def calibration_text(d, tok):
    from .fragments import pairs

    meta = {r["case"]: r["group"] for r in matrix(d, ["cal"])}
    cases = []
    for r in pairs(d):
        if r["split"] != "cal":
            continue
        if meta.pop(r["case"]) != r["group"]:
            raise ValueError("Changed calibration partition")
        cases.append((r["case"], r["group"], [truncate(r[k], tok) for k in ("human", "ai")]))
    if meta or not cases:
        raise ValueError("Incomplete calibration materials")
    return sorted(cases)


def service_materials():
    from . import challenge_generate
    from . import service_inputs as src

    answers = {}
    for model in src.MODELS:
        todo = {r["case"]: r for r in src.jobs(model)}
        answers[model] = challenge_generate.read_existing(model, todo, src.GENERATIONS)
        if set(answers[model]) != set(todo):
            raise ValueError("Missing generation")
    public = {r["case"]: r for r in read(src.OUTPUT)}
    for r in src.subjects():
        timepoint = public.pop(r["case"])
        texts = {k: t for k, t, _ in src.collection(r, answers) if t.strip()}
        if timepoint["group"] != r["group"] or set(texts) != set(timepoint["sides"]):
            raise ValueError("Missing service record")
        yield r["case"], r["group"], {"native": texts}
    if public or any(answers.values()):
        raise ValueError("Unexpected additional service details")


def materials(d):
    from . import transfer_review as tr

    for name, domain in tr.SETTINGS.items():
        if domain != d:
            continue
        split = "external" if name in tr.study.ARCHIVES else "test"
        for row, raw, _ in tr.archives(name, True):
            if row["split"] != split:
                continue
            yield (
                name,
                row["case"],
                row["group"],
                {v: {k: raw[v][k] for k in x} for v, x in row["views"].items()},
            )
    if d == "context-recall":
        for case, group, views in service_materials():
            yield "service", case, group, views


def predict(cases, fitted):
    for row in cases:
        outputs = {}
        for view, hashed in sorted(row["views"].items()):
            outputs[view] = {m: [float(z[i]) for z in fitted] for m, i in sorted(hashed.items())}
        yield {**row, "views": outputs}


def build(d, tok):
    train, source = train_text(d)
    cal = calibration_text(d, tok)
    train_groups = {g for g, _ in train}
    past = set(train_groups) | {g for _, g, _ in cal}
    if len(past) < len(train_groups) + len({g for _, g, _ in cal}):
        raise ValueError("Calibration groups overlap training")
    cases, lookup = [], {}
    for name, case, group, views in materials(d):
        if group in past:
            raise ValueError("Training or calibration subject reached transfer evaluation")
        data = {}
        for view, texts in views.items():
            data[view] = {}
            for m, t in texts.items():
                fragment = truncate(t, tok)
                data[view][m] = lookup.setdefault(fragment, len(lookup))
        cases.append(dict(panel=name, case=case, group=group, views=data))
    print(
        d, "train", len(train) // 2, "cal", len(cal), "test", len(cases), "distinct", len(lookup), flush=True
    )
    cal_inputs = [v for _, _, pair in cal for v in pair]
    fitinfo = {}
    cal_raw, test_raw = [], []
    for kind in score.KINDS:
        vocab = vocabulary(train, kind)
        params, diag = fit(design(kind, vocab, [text for g, text in train]))

        def apply(texts):
            return params[0] + design(kind, vocab, texts) @ params[1:]

        z = apply(cal_inputs)
        cfg = calibrate(labels(len(z)), z)
        cal_raw.append(z)
        test_raw.append(apply(list(lookup)))
        fitinfo[kind] = dict(features=len(vocab), calibration=cfg, optimizer=diag)
        if kind == "shape":
            if set("".join(vocab)) - set(score.TYPES) - score.PUNCT:
                raise ValueError("Unexpected literal in shape vocabulary")
            dest = score.DIRECTORY / f"{d}.jsonl.gz"
            write(
                dest,
                (
                    dict(term=k, idf=v, w=float(w))
                    for (k, v), w in zip(vocab.items(), params[1:], strict=True)
                ),
            )
            fitinfo[kind].update(intercept=float(params[0]), sha256=sha256(dest))
        print(d, kind, len(vocab), diag["iterations"], flush=True)
    out = score.OUT / d
    write(
        out / "cal.jsonl.gz",
        (
            dict(case=c, group=g, scores=[z[2 * i : 2 * i + 2].tolist() for z in cal_raw])
            for i, (c, g, _) in enumerate(cal)
        ),
    )
    write(out / "scores.jsonl.gz", predict(cases, test_raw))
    save_json(
        out / "fit.json",
        dict(
            domain=d,
            version=score.VERSION,
            training=source,
            train_groups=len(train_groups),
            cal=len(cal),
            test=len(cases),
            parameters=fitinfo,
            order=list(score.KINDS),
            scores=sha256(out / "scores.jsonl.gz"),
            calibration=sha256(out / "cal.jsonl.gz"),
        ),
    )


def main():
    from .fragments import tokenizer

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domains", nargs="*")
    args = cli.parse_args()
    tok = tokenizer()
    with threadpool_limits(1):
        for d in args.domains or sorted(writing.TEXT_DOMAINS):
            if d not in writing.TEXT_DOMAINS:
                raise ValueError(d)
            build(d, tok)


if __name__ == "__main__":
    main()
