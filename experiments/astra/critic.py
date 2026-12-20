"""One offline writer/critic round, fitted without any dev, calibration or test samples."""

import argparse
import statistics
from collections import Counter, defaultdict

import numpy as np
from core import (
    DATA,
    SOURCES,
    WORK,
    dump,
    index,
    read,
    require,
    save,
    save_rows,
    uid,
)
from corpus import gather
from evidence import KEYS, NAMES, evidence, extract, fit, fold
from generation import CONTROLS, approved, feedback_input

NOTES = {
    "rhythm": (
        "先分清哪几句话需要放在一起，按事情发展的快慢安排长短句和段落。",
        "Let the pace of the material determine the shape of the sentences and paragraphs.",
    ),
    "voices": (
        "交代材料中具体的人、行为或例子，核对叙述视角。",
        "Choose a consistent point of view and ground general claims in a concrete case.",
    ),
    "marks": (
        "请核对停顿和引语，用句意决定标点，去掉不必要的插话。",
        "Review the punctuation against the sense of the sentences and trim redundant asides.",
    ),
    "words": (
        "删掉空泛过渡语和无用修饰，明确各段之间的实际关系。",
        "Cut stock transitions and unnecessary modifiers. State the relation between ideas precisely.",
    ),
    "repeat": (
        "找出重复的措辞和段首，把重复意思合并，再用腾出的篇幅补足细节。",
        "Look for repeated openings or expressions. Combine redundant passages and use that space to supply missing detail.",
    ),
}
CATEGORIES = {
    "rhythm": "sentence variability paragraph para_spread long short single",
    "voices": "self you digits",
    "marks": "comma colon bracket quotes questions dash punct",
    "words": "link hedge multi",
    "repeat": "lex bigram trigram open start",
}
GROUPS = {k: name for name, contents in CATEGORIES.items() for k in contents.split()}


def critique(doc, x, model):
    lang = doc["lang"]
    scores = []
    for k, b in zip(KEYS, model["coefficients"]):
        info = model["features"][k]
        delta = float(np.clip((x[k] - info["mu"]) / info["sd"], -3, 3)) * b
        scores.append((delta, k))
    notes = []
    seen = set()
    factors = []
    for contribution, k in sorted(scores, reverse=True):
        if GROUPS[k] in seen or contribution <= 0:
            continue
        seen.add(GROUPS[k])
        notes.append(NOTES[GROUPS[k]][0 if lang == "zh" else 1])
        factors.append(dict(key=k, metric=NAMES[k], value=x[k], log_odds_contribution=round(contribution, 5)))
        if len(notes) == 2:
            break
    if not notes:
        notes = [NOTES["voices"][0 if lang == "zh" else 1]]
    return notes, factors


def reference(docs, metrics):
    return {str(i): fit([r for r in docs if fold(r["group"]) != i], metrics) for i in range(5)}


def prepare(budget):
    from overlap import quarantine

    src = index(SOURCES)
    excluded = quarantine(src)
    train = {k: r for k, r in src.items() if r["split"] == "train" and k not in excluded}
    drafts = [x for k, x in approved(CONTROLS).items() if k in train]
    docs, _ = gather(train, drafts)
    features = {d["id"]: extract(d["text"], d["lang"])[0] for d in docs}
    models = reference(docs, features)
    ordered = defaultdict(list)
    for d in docs:
        if not d["y"]:
            continue
        fold_id = fold(d["group"])
        m = models[str(fold_id)][d["lang"]]
        require(d["group"] not in m["training_groups"], "feedback leak")
        x = features[d["id"]]
        notes, factors = critique(d, x, m)
        ev = evidence(m, x)
        record = dict(
            id=uid("feedback", d["receipt_id"]),
            source_id=d["source_id"],
            parent_id=d["receipt_id"],
            domain=d["domain"],
            parent_sha256=d["text_sha256"],
            suggestions=notes,
            factors=factors,
            fold=fold_id,
            baseline_logit=ev["baseline_logit"],
            reference_id=ev["reference_id"],
        )
        ordered[d["domain"]].append(record)
    # Equal round-robin across genres, half of slots by score and half by pre-specified hash.
    lists = {}
    for domain, items in ordered.items():
        by_score = sorted(items, key=lambda x: (-x["baseline_logit"], x["id"]))
        random = sorted(items, key=lambda x: uid("editorial", x["id"]))
        selected = []
        seen = set()
        while len(selected) < len(items):
            pool = by_score if len(selected) % 2 == 0 else random
            r = next(u for u in pool if u["id"] not in seen)
            seen.add(r["id"])
            selected.append(dict(r, selection="high" if len(selected) % 2 == 0 else "hash"))
        lists[domain] = selected
    target = []
    for i in range(max(map(len, lists.values()))):
        for domain in sorted(lists):
            if len(lists[domain]) > i and len(target) < budget:
                target.append(lists[domain][i])
    if feedback_input().exists():
        require(list(read(feedback_input())) == target, "Feedback list is already frozen")
    save(WORK / "feedback_models.json", models)
    save_rows(feedback_input(), target)
    print(
        "train originals",
        len(drafts),
        "revision requests",
        len(target),
        dict(Counter(x["domain"] for x in target)),
    )


def evaluate():
    from difflib import SequenceMatcher

    from core import canon, load

    requests = index(feedback_input(), "source_id")
    src = index(SOURCES)
    revised = approved(["revision"])
    parents = approved(CONTROLS)
    models = load(WORK / "feedback_models.json")
    results = []
    for sid, draft in revised.items():
        r = src[sid]
        a = requests[sid]
        m = models[str(a["fold"])][r["lang"]]
        require(r["split"] == "train" and r["group"] not in m["training_groups"], "Held-out feedback")
        x = extract(draft["text"], r["lang"])[0]
        ev = evidence(m, x)
        require(ev["reference_id"] == a["reference_id"], "scorer changed")
        body = parents[sid]
        require(body["id"] == a["parent_id"] and body["text_sha256"] == a["parent_sha256"], "parent changed")
        ratio = SequenceMatcher(None, canon(draft["text"]), canon(body["text"]), autojunk=False).ratio()
        results.append(
            dict(
                id=draft["id"],
                source_id=sid,
                identical=draft["text_sha256"] == body["text_sha256"],
                similarity=round(ratio, 8),
                retained=ratio < 0.95,
                parent=a["parent_id"],
                selection=a["selection"],
                domain=r["domain"],
                before=a["baseline_logit"],
                after=ev["baseline_logit"],
                delta=round(ev["baseline_logit"] - a["baseline_logit"], 6),
            )
        )
    out = dict(
        requests=len(requests),
        accepted=len(results),
        identical=sum(r["identical"] for r in results),
        retained=sum(r["retained"] for r in results),
        similarity_threshold=0.95,
    )
    for tag in ("high", "hash", "all", "all_unique", "high_unique", "hash_unique"):
        pool = [r for r in results if not tag.endswith("_unique") or r["retained"]]
        group = tag.split("_")[0]
        deltas = [r["delta"] for r in pool if group == "all" or r["selection"] == group]
        if deltas:
            out[tag] = dict(
                n=len(deltas),
                decreased=sum(x < 0 for x in deltas),
                mean_delta=round(statistics.mean(deltas), 5),
                median_delta=round(statistics.median(deltas), 5),
            )
    save_rows(DATA / "revision_outcomes.jsonl", results)
    save(DATA / "revision_audit.json", out)
    print(dump(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--budget", type=int, default=144)
    a = p.parse_args()
    if a.evaluate:
        evaluate()
    else:
        prepare(a.budget)
