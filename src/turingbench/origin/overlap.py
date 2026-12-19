"""Is performance confined to texts sharing exact spans with direct-reader training inputs?"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict

from . import segments, writing
from .catalog import ARTIFACTS, DATA, RESULTS, load_json, save_json, sha256
from .common import read, write

WINDOWS = (6, 12)
SIDES = ("human", "ai")
HOME = DATA / "text-overlap"
OUTPUT = RESULTS / "text-transfer" / "overlap.json"
MIN_GROUPS = 20
TAGS = ("common", "long", "new12", "new6")
METRICS = ("auc", "brier", "issued_fpr", "issued_tpr", "coverage")


class Index:
    """Object equality, not probabilistic hashing. New test words map to an unseen symbol."""

    def __init__(self):
        self.vocabulary = {}
        self.whole = {}
        self.lookup = {k: {} for k in WINDOWS}
        self.totals = Counter()

    def encode(self, problem, register):
        words = writing.TOKEN.findall("".join(problem["parts"]).lower())
        vocab = self.vocabulary
        if register:
            ids = (vocab.setdefault(w, len(vocab) + 1) for w in words)
        else:
            ids = (vocab.get(w, 0) for w in words)
        return array("I", ids)

    @staticmethod
    def windows(sequence, width):
        raw = sequence.tobytes()
        size = sequence.itemsize
        for i in range(0, size * (len(sequence) - width + 1), size):
            yield raw[i : i + size * width]

    def add(self, problem, side):
        j = SIDES.index(side)
        mask = 1 << j
        seq = self.encode(problem, True)
        self.totals[side + "_materials"] += 1
        self.totals[side + "_units"] += len(seq)
        if seq:
            raw = seq.tobytes()
            self.whole[raw] = self.whole.get(raw, 0) | mask
        for k, table in self.lookup.items():
            for key in self.windows(seq, k):
                table[key] = table.get(key, 0) | mask

    def describe(self, problem):
        seq = self.encode(problem, False)
        result = dict(units=len(seq), exact=self.whole.get(seq.tobytes(), 0))
        for k, table in self.lookup.items():
            counts = Counter(table.get(key, 0) for key in self.windows(seq, k))
            # Number of positions seen on the human side only, AI side only, or both.
            result[str(k)] = [counts[i] for i in (1, 2, 3)]
        return result


def training():
    from .fragments import PRIVATE

    spec = load_json(ARTIFACTS / "training-direct.json")
    index = Index()
    pairs = {}
    if set(spec["data"]) != set(writing.TEXT_DOMAINS):
        raise ValueError("Unexpected direct-reader domain list")
    for d, detail in sorted(spec["data"].items()):
        path = PRIVATE / f"{d}.jsonl.gz"
        public = segments.INPUT / path.name
        if sha256(path) != detail["input_set_sha256"] or sha256(public) != detail["supervision_sha256"]:
            raise ValueError("Wrong direct-reader training archive")
        if detail["train_pairs"] <= 0:
            raise ValueError("Empty training partition")
        used = 0
        for r, meta in zip(read(path), read(public), strict=True):
            if r["case"] != meta["case"] or meta["split"] != r["split"]:
                raise ValueError("Changed direct training order")
            if r["split"] != "train" or used == detail["train_pairs"]:
                continue
            for side, q in zip(SIDES, r["inputs"], strict=True):
                index.add(q, side)
            used += 1
        if used != detail["train_pairs"]:
            raise ValueError("Incomplete direct training")
        pairs[d] = used
        print("training", d, used, flush=True)
    return index, dict(
        pairs=pairs,
        counts=dict(index.totals),
        reader=spec["adapter_sha256"],
        windows=list(WINDOWS),
        version=segments.VERSION,
    )


def prepare():
    from . import transfer_review
    from .fragments import tokenizer

    idx, details = training()
    tok = tokenizer()
    files = {}
    for name in sorted(transfer_review.SETTINGS):
        path = HOME / f"{name}.jsonl.gz"
        seen = set()
        records = []
        for r, texts, _ in transfer_review.archives(name, True):
            c = r["case"]
            raw = texts["native"]
            if c in seen or set(raw) != set(r["views"]["native"]):
                raise ValueError("Missing or duplicate native material")
            seen.add(c)
            hits = {m: idx.describe(segments.segment(t, tok)) for m, t in sorted(raw.items())}
            records.append(dict(case=c, split=r["split"], hits=hits))
        if not seen:
            raise ValueError("Empty reader archive")
        write(path, records)
        files[name] = sha256(path)
        print("tested", name, len(records), flush=True)
    save_json(HOME / "index.json", dict(details, files=files))


def measures(articles, k):
    ok = [v for v in articles if v["units"] >= k]
    windows = sum(v["units"] - k + 1 for v in ok)
    row = dict(eligible=len(ok), windows=windows)
    for target, keys in [("human", (0, 2)), ("ai", (1, 2)), ("either", (0, 1, 2))]:
        counts = [sum(v[str(k)][i] for i in keys) for v in ok]
        row[target] = dict(
            articles=sum(c > 0 for c in counts),
            positions=sum(counts),
            share=sum(counts) / windows if windows else None,
        )
    return row


def describe(articles):
    return dict(
        n=len(articles),
        units=sum(v["units"] for v in articles),
        exact={k: sum(v["exact"] & (1 << i) != 0 for v in articles) for i, k in enumerate(SIDES)},
        exact_either=sum(v["exact"] != 0 for v in articles),
        windows={str(k): measures(articles, k) for k in WINDOWS},
    )


def strata(hits):
    yield "common"
    if min(v["units"] for v in hits.values()) < max(WINDOWS):
        return
    yield "long"
    for k in reversed(WINDOWS):
        if not any(sum(v[str(k)]) for v in hits.values()):
            yield "new" + str(k)


def phrase(v, k):
    h, m, both = v[str(k)]
    n = v["units"] - k + 1
    if n <= 0 or min(h, m, both) < 0 or h + m + both > n:
        raise ValueError("Bad position denominator")
    return (m - h) / n


def assess(rows, model, tag, draws):
    from . import metrics, review_metrics

    outcomes = [r["scores"]["native"][m]["review"] for r in rows for m in ("human", model)]
    groups = [r["group"] for r in rows for _ in range(2)]
    y = [0, 1] * len(rows)
    p, high, decisions = zip(*outcomes, strict=True)
    n_boot = draws if len(set(groups)) >= MIN_GROUPS else 0
    import numpy as np

    summary, _ = review_metrics.assess(y, p, groups, np.asarray(high), decisions, draws=n_boot)
    out = {k: summary[k] for k in METRICS}
    if n_boot:
        intervals = {**summary["interval"], **summary["issued_interval"]}
        out["interval"] = {k: intervals[k] for k in METRICS}
    if tag == "long":
        for k in WINDOWS:
            z = [phrase(r["hits"][m], k) for r in rows for m in ("human", model)]
            # A positive affine transform preserves ordering and allows the bounded-score bootstrap.
            dist, _ = metrics.grouped_metrics(
                y, [(x + 1) / 2 for x in z], groups, {"high": 0.5}, draws=n_boot
            )
            out["phrase" + str(k)] = dict(auc=dist["auc"], interval=dist.get("interval", {}).get("auc"))
    return out


def summarize(name, manifest, draws=1000):
    from . import transfer_review
    from .challenge_files import MODELS
    from .text_transfer import ARCHIVES

    path = HOME / f"{name}.jsonl.gz"
    if sha256(path) != manifest["files"][name]:
        raise ValueError("Wrong overlap archive")
    cases = {}
    for r in read(path):
        c = r["case"]
        if c in cases:
            raise ValueError("Nonunique prompt")
        cases[c] = r
    sources = ("human", *(() if name in ARCHIVES else ("ai",)), *MODELS)
    missing = defaultdict(Counter)
    splits = defaultdict(list)
    totals = Counter()
    for r in transfer_review.rows(name):
        c = r["case"]
        part = r["split"]
        hits = cases.pop(c)
        if part != hits["split"] or set(r["scores"]["native"]) != set(hits["hits"]):
            raise ValueError("Unmatched test input")
        totals[part] += 1
        if set(hits["hits"]) - set(sources):
            raise ValueError("Unknown generation source")
        if set(sources) - set(hits["hits"]):
            missing[part].update(set(sources) - set(hits["hits"]))
            continue
        splits[part].append(dict(group=r["group"], hits=hits["hits"], scores=r["scores"]))
    if cases or set(totals) != set(splits):
        raise ValueError("Unmatched or empty partition")
    out = {}
    for part, pool in sorted(splits.items()):
        common = {m: describe([r["hits"][m] for r in pool]) for m in sources}
        samples = {}
        for tag in TAGS:
            selection = [r for r in pool if tag in strata(r["hits"])]
            samples[tag] = dict(
                pairs=len(selection),
                groups=len({r["group"] for r in selection}),
                models={m: assess(selection, m, tag, draws) for m in sources[1:]} if selection else {},
            )
        out[part] = dict(tasks=totals[part], missing=dict(missing[part]), hits=common, samples=samples)
    return out


def macro(reports):
    from statistics import mean

    results = {}
    for limit in ("new12", "new6"):
        tables = {
            k: v["test"]["samples"]
            for k, v in reports.items()
            if k.startswith("held-") and "test" in v and v["test"]["samples"][limit]["groups"] >= MIN_GROUPS
        }
        if not tables:
            continue
        by_sample = {}
        for tag in ("common", "long", limit):
            models = next(iter(tables.values()))[tag]["models"]
            means = {}
            for m in models:
                means[m] = {
                    metric: mean(v[tag]["models"][m][metric] for v in tables.values()) for metric in METRICS
                }
                if tag == "long":
                    for k in WINDOWS:
                        key = "phrase" + str(k)
                        means[m][key] = mean(v[tag]["models"][m][key]["auc"] for v in tables.values())
            by_sample[tag] = dict(pairs=sum(v[tag]["pairs"] for v in tables.values()), models=means)
        results[limit] = dict(names=sorted(tables), samples=by_sample)
    return results


def summary():
    from .transfer_review import SETTINGS

    manifest = load_json(HOME / "index.json")
    if (
        manifest["reader"] != sha256(segments.ADAPTER / "adapter_model.safetensors")
        or set(manifest["files"]) != set(SETTINGS)
        or manifest["version"] != segments.VERSION
        or manifest["windows"] != list(WINDOWS)
    ):
        raise ValueError("Cannot match the overlap checks to the original reader")
    results = {}
    for name in sorted(SETTINGS):
        results[name] = summarize(name, manifest)
        print(
            name, {k: [v["samples"][s]["pairs"] for s in TAGS] for k, v in results[name].items()}, flush=True
        )
    save_json(OUTPUT, dict(training=manifest, reports=results, macro=macro(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "summary"])
    command = parser.parse_args().step
    (prepare if command == "prepare" else summary)()
