"""Blind input reconstruction and pre-specified surface-form probes, separate from model selection."""

import argparse
import re
from collections import Counter

import numpy as np
from core import (
    DATA,
    OUT,
    WORK,
    dump,
    index,
    load,
    normalize,
    read,
    require,
    save,
    save_rows,
)
from corpus import DOCS, MATCHED, PAIRS
from evidence import evidence, extract, fold, language
from measurement import probability, score, slices, weights_for
from sklearn.linear_model import LogisticRegression
from supervision import REFERENCES, STATS, chat, target, tokenizer, view_path

RESULTS = OUT / "results"
FEATURES = {
    "punctuation": ["comma", "colon", "bracket", "quotes", "questions", "digits", "dash", "punct"],
    "structure": ["sentence", "variability", "paragraph", "para_spread", "long", "short", "single"],
    "lexical": ["lex", "bigram", "trigram", "open", "start"],
}


def blind_audit():
    """Rebuild every model prefix using only its text and a reference, excluding labels and provenance."""
    tok = tokenizer()
    refs = load(REFERENCES)
    oof = load(STATS)
    totals = Counter()
    for view, path in (("full", DOCS), ("matched", MATCHED)):
        ids = index(path)
        for part in ("train", "dev", "cal", "test"):
            for row in read(view_path(part, view)):
                doc = ids[row["id"]]
                text = doc["text"]
                lang = language(text)
                bank = oof[str(fold(doc["group"]))] if part == "train" else refs
                # At no point does the reconstruction use the document's gold label, writer or domain.
                x, _ = extract(text, lang)
                observations = evidence(bank[lang], x)["observations"]
                prefix = chat(tok, text, observations, True) + target(observations)
                require(
                    prefix == row["prompt"] + row["supervised_analysis"],
                    "unexpected metadata in scoring input",
                )
                require(doc["group"] not in bank[lang]["training_groups"], "group leak")
                require(prefix.count("<|im_start|>assistant\n") == 1, "unexpected assistant boundary")
                totals[part + "-" + view] += 1
    out = dict(
        checked=sum(totals.values()),
        by_split=dict(totals),
        different=0,
        inputs="normalized body plus a training-only reference. Reference fold only for training records.",
        checked_through="after verified analysis, immediately before label token",
    )
    save(RESULTS / "blind_reconstruction.json", out)
    print("blind reconstruction", dump(out), flush=True)
    return out


def surface(view, split):
    features = index(DATA / "metrics.jsonl.gz")
    documents = list(read(DOCS if view == "full" else MATCHED))
    evaluation = [r for r in documents if r["split"] == split]
    for name, keys in FEATURES.items():

        def matrix(seq):
            return np.asarray([[features[r["id"]]["x"][k] for k in keys] for r in seq])

        for lang in ("zh", "en"):
            train = [r for r in documents if r["split"] == "train" and r["lang"] == lang]
            test = [r for r in evaluation if r["lang"] == lang]
            x = matrix(train)
            y = np.array([r["y"] for r in train])
            w = weights_for(train)
            mu = np.average(x, weights=w, axis=0)
            sd = np.maximum(np.sqrt(np.average((x - mu) ** 2, weights=w, axis=0)), 0.001)
            clf = LogisticRegression(C=0.35, max_iter=500).fit(
                np.clip((x - mu) / sd, -3, 3), y, sample_weight=w
            )
            scores = clf.predict_proba(np.clip((matrix(test) - mu) / sd, -3, 3))[:, 1]
            for r, p in zip(test, scores):
                r[name] = float(p)
    return {k: score(evaluation, k)["auc"] for k in FEATURES}


def probe_layout():
    from model import CALIBRATION, open_adapter, predict, seed_all

    seed_all()
    local, tok = open_adapter()
    cal = load(CALIBRATION)["full"]
    refs = load(REFERENCES)
    records = [r for r in read(DOCS) if r["split"] == "test"]
    before = index(RESULTS / "full_test.jsonl")
    requests = []
    for r in records:
        text = normalize(re.sub(r"\s*\n+\s*", " ", r["text"]))
        require(
            "\n" not in text and re.sub(r"\s+", "", text) == re.sub(r"\s+", "", r["text"]), "nonlayout change"
        )
        lang = language(text)
        features, _ = extract(text, lang)
        obs = evidence(refs[lang], features)["observations"]
        requests.append(dict(id=r["id"], prompt=chat(tok, text, obs), supervised_analysis=target(obs)))
    scores = predict(local, tok, requests)
    rows = []
    for r in records:
        old = before[r["id"]]
        rows.append(
            dict(
                id=r["id"],
                source_id=r["source_id"],
                split=r["split"],
                group=r["group"],
                y=r["y"],
                domain=r["domain"],
                lang=r["lang"],
                p_ai=old["p_ai"],
                p_single_paragraph=probability(scores[r["id"]]["margin"], cal),
            )
        )
    save_rows(RESULTS / "layout_probe.jsonl", rows)
    result = slices(
        rows,
        [r for r in read(PAIRS) if r["split"] == "test"],
        "full",
        ["p_ai", "p_single_paragraph"],
        nboot=600,
    )
    result["flips"] = sum((r["p_ai"] >= 0.5) != (r["p_single_paragraph"] >= 0.5) for r in rows)
    result["method"] = (
        "Fold paragraphs into one without changing non-space code points. Recompute statistics, use the frozen adapter and original full-text calibration."
    )
    save(RESULTS / "layout_probe.json", result)
    print("layout", dump(result["all"]["methods"]), "changed", result["flips"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preflight", action="store_true")
    opts = p.parse_args()
    if opts.preflight:
        blind_audit()
        x = {v: surface(v, "dev") for v in ("full", "matched")}
        save(WORK / "surface_dev.json", x)
        print("surface dev", dump(x))
    else:
        x = {v: surface(v, "test") for v in ("full", "matched")}
        save(RESULTS / "surface_test.json", x)
        print("surface test", dump(x), flush=True)
        probe_layout()


if __name__ == "__main__":
    main()
