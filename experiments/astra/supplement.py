"""A separate, post-training session challenge. Only the test writer changes; no model selection."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from core import (
    CODEX,
    DATA,
    OUT,
    SOURCES,
    TASKS,
    append,
    dump,
    hash_file,
    index,
    load,
    normalize,
    read,
    require,
    save,
    save_rows,
    sha,
    size,
    uid,
)
from corpus import DOCS, PAIRS, gather, integrity, matched
from direct import RULES
from generation import make_record

SUP = OUT / "supplement"
PLAN = SUP / "plan.json"
RECEIPTS = SUP / "astra-extra.jsonl"
QUOTAS = {"zh-essay": 8, "zh-fiction": 4, "zh-tutorial": 10, "en-blog": 8, "en-proposal": 12}


def plan():
    tasks = index(TASKS)
    fixed = set(load(DATA / "astra_plan.json"))
    eligible = {p["source_id"] for p in read(PAIRS) if p["split"] == "test"} - fixed
    ids = []
    for domain, quota in QUOTAS.items():
        pool = sorted(
            [i for i in eligible if tasks[i]["domain"] == domain],
            key=lambda k: (tasks[k]["target"], uid("additional-session", k)),
        )
        require(len(pool) >= quota, "insufficient unseen cards")
        for j in range(quota):
            stratum = pool[len(pool) * j // quota : len(pool) * (j + 1) // quota]
            ids.append(min(stratum, key=lambda k: uid("holdout-v1", k)))
    obj = dict(
        source_ids=ids,
        quotas=QUOTAS,
        task_sha256=hash_file(TASKS),
        primary_pairs_sha256=hash_file(PAIRS),
        primary_docs_sha256=hash_file(DOCS),
        weights_sha256=hash_file(OUT / "model/adapter/adapter_model.safetensors"),
        procedure="One card per target-length stratum per genre, selected by hash from primary test sources without a session draft. Independent of scores.",
    )
    if PLAN.exists():
        require(obj == load(PLAN), "Supplement plan or trained model changed")
    else:
        save(PLAN, obj)
    return {i: tasks[k] for i, k in enumerate(ids, 1)}


def add(cards, inputs):
    current = index(RECEIPTS, "source_id") if RECEIPTS.exists() else {}
    pending = []
    for k, raw in inputs.items():
        i = int(k)
        task = cards[i]
        sid = task["id"]
        if sid in current:
            require(current[sid]["raw"] == raw, "draft already recorded")
            continue
        body = normalize(raw)
        n = size(body, task["lang"])
        target = task["target"]
        print(i, n, "of", target, round(n / target, 2))
        require(
            0.55 <= n / target <= 1.6 and body.count("\n\n") >= 2 and "<|" not in body,
            "complete the article before submitting",
        )
        pending.append(
            dict(
                id=uid("post-training-session-v1", sid),
                source_id=sid,
                card=task,
                model=CODEX,
                channel="codex-session",
                batch_index=i,
                imported_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                model_basis="Host session metadata. Not an API-signed receipt.",
                instructions=RULES,
                task_sha256=sha(dump(task)),
                units=n,
                raw=raw,
                raw_sha256=sha(raw),
                text=body,
                text_sha256=sha(body),
            )
        )
    for r in pending:
        append(RECEIPTS, r)
    print("post-training submissions", len(current) + len(pending), "/", len(cards))


def build(cards):
    from overlap import check

    sources = index(SOURCES)
    items = index(RECEIPTS, "source_id")
    require(set(items) == {t["id"] for t in cards.values()}, "missing supplemental draft")
    records = []
    for sid, entry in items.items():
        task = cards[entry["batch_index"]]
        require(
            sources[sid]["split"] == "test"
            and task["id"] == sid
            and entry["card"] == task
            and entry["model"] == CODEX
            and entry["text"] == normalize(entry["raw"])
            and entry["raw_sha256"] == sha(entry["raw"])
            and entry["task_sha256"] == sha(dump(task)),
            "draft drift",
        )
        records.append(
            make_record(
                sources[sid],
                task,
                "post_training",
                entry["id"],
                CODEX,
                entry["raw"],
                {
                    k: entry[k]
                    for k in ("batch_index", "channel", "model_basis", "instructions", "imported_utc")
                },
                entry["text"],
            )
        )
    save_rows(
        SUP / "quality.jsonl", ({k: r[k] for k in ("id", "source_id", "check", "accepted")} for r in records)
    )
    print(
        "automatic flags",
        [(r["receipt"]["batch_index"], r["check"]["issues"]) for r in records if not r["accepted"]],
    )
    docs, pairs = gather(sources, [r for r in records if r["accepted"]])
    integrity(docs, pairs)
    primary = index(DOCS)
    require(all(d["id"] not in primary if d["y"] else d == primary[d["id"]] for d in docs), "mixed sources")
    all_docs = [*primary.values(), *[d for d in docs if d["y"]]]
    integrity(all_docs, [*read(PAIRS), *pairs])
    audit = check(all_docs)
    require(audit["longest"] < 80, "long match with a different fold")
    save(SUP / "passages.json", audit)
    save_rows(SUP / "documents.jsonl.gz", docs)
    save_rows(SUP / "pairs.jsonl", pairs)
    save_rows(SUP / "matched.jsonl.gz", matched(pairs, {d["id"]: d for d in docs}))
    print("test-only supplement", len(pairs), "pairs", len(docs), "documents", len(all_docs), "unique pooled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", nargs=2, type=int)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    cards = plan()
    if args.submit:
        add(cards, json.loads(sys.stdin.buffer.read().decode("utf-8-sig")))
    elif args.build:
        build(cards)
    elif args.cards:
        for i in range(args.cards[0], args.cards[1] + 1):
            c = cards[i]
            print(i, c["domain"], c["target"], c["scope"], c["topic"])
    else:
        print("locked cards", len(cards), hash_file(PLAN))
        print({d: [r["target"] for r in cards.values() if r["domain"] == d] for d in QUOTAS})
