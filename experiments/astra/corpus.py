"""Construct unique documents, source-linked pairs and exactly matched-length probes."""

from __future__ import annotations

from collections import Counter, defaultdict

from core import (
    CODEX,
    DATA,
    EN,
    HAN,
    SOURCES,
    SPLITS,
    TASKS,
    dump,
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
from engine import MEDIUM, SMALL
from generation import CONTROLS, approved, session_records

DOCS = DATA / "documents.jsonl.gz"
PAIRS = DATA / "pairs.jsonl"
MATCHED = DATA / "matched.jsonl.gz"


def doc(source, ai=None):
    text = ai["text"] if ai else source["text"]
    # The pooled benchmark and inference use identical normalization for either origin.
    text = normalize(text)
    sid = source["id"]
    identifier = uid("blind", sid, sha(text))
    model = ai["model"] if ai else None
    return dict(
        id=identifier,
        source_id=sid,
        split=source["split"],
        lang=source["lang"],
        domain=source["domain"],
        scope=source["scope"],
        group=source["group"],
        y=int(ai is not None),
        origin="generated" if ai else "historical",
        model=model,
        phase=ai["phase"] if ai else "archive",
        receipt_id=ai["id"] if ai else None,
        text=text,
        text_sha256=sha(text),
        units=size(text, source["lang"]),
    )


def track(row):
    if row["model"] == CODEX:
        return "astra"
    if row["model"] == MEDIUM:
        return "transfer"
    if row["phase"] == "revision":
        return "revision"
    if row["model"] == SMALL:
        return "control"
    raise ValueError("unrecognized attribution")


def pair(a, b):
    require(a["source_id"] == b["source_id"] and not a["y"] and b["y"], "bad pair")
    return dict(
        id=uid("pair", a["id"], b["id"]),
        source_id=a["source_id"],
        human_id=a["id"],
        ai_id=b["id"],
        track=track(b),
        domain=a["domain"],
        split=a["split"],
        lang=a["lang"],
        group=a["group"],
    )


def gather(rows, drafts):
    docs = {}
    pairs = []
    seen = set()
    for draft in sorted(drafts, key=lambda z: z["id"]):
        require(draft["accepted"], "quality gate failed")
        source = rows[draft["source_id"]]
        a = doc(source)
        b = doc(source, draft)
        require(b["id"] not in docs and b["text_sha256"] not in seen, "duplicate output")
        require(a["text_sha256"] != b["text_sha256"], "identical pair")
        seen.add(b["text_sha256"])
        docs[a["id"]] = a
        docs[b["id"]] = b
        pairs.append(pair(a, b))
    return list(docs.values()), pairs


def strict_cut(text, lang, n):
    # End both excerpts immediately after the nth unit, even within a sentence.
    matches = (HAN if lang == "zh" else EN).finditer(text)
    for i, m in enumerate(matches, 1):
        if i == n:
            return text[: m.end()]
    raise ValueError("insufficient content")


def matched(pairs, docs):
    for p in pairs:
        a = docs[p["human_id"]]
        b = docs[p["ai_id"]]
        length = min(a["units"], b["units"], 500 if a["lang"] == "zh" else 280)
        for d in (a, b):
            body = strict_cut(d["text"], d["lang"], length)
            require(size(body, d["lang"]) == length, "unmatched units")
            yield dict(
                **{k: d[k] for k in ("source_id", "split", "lang", "domain", "group", "y", "model", "phase")},
                id=uid("matched", p["id"], d["id"]),
                pair_id=p["id"],
                track=p["track"],
                parent=d["id"],
                units=length,
                text=body,
                text_sha256=sha(body),
            )


def integrity(docs, pairs):
    ids = {x["id"]: x for x in docs}
    require(
        len(ids) == len(docs) and len({r["text_sha256"] for r in docs}) == len(docs), "document duplicates"
    )
    require(len({p["id"] for p in pairs}) == len(pairs), "pair duplicates")
    require(set(ids) == {x[k] for x in pairs for k in ("human_id", "ai_id")}, "orphan")
    for key in ("source_id", "group", "text_sha256"):
        m = defaultdict(set)
        for r in docs:
            m[r[key]].add(r["split"])
        require(all(len(v) == 1 for v in m.values()), f"{key} leakage")
    for row in docs:
        require(
            row["text"] == normalize(row["text"]) and sha(row["text"]) == row["text_sha256"], "broken record"
        )
        require(not row["model"] == MEDIUM or row["split"] == "test", "transfer model leak")
        require(not row["phase"] == "revision" or row["split"] == "train", "held-out feedback")
    for p in pairs:
        require(p == pair(ids[p["human_id"]], ids[p["ai_id"]]), "pair drift")


def build():
    from overlap import check, quarantine

    src = index(SOURCES)
    blocked = quarantine(src)
    tasks = index(TASKS)
    direct = list(session_records(src, tasks))
    require(len(direct) == len(load(DATA / "astra_plan.json")), "Codex session incomplete")
    usable = [x for x in direct if x["accepted"]]
    edits = index(DATA / "revision_outcomes.jsonl")
    revised = approved(["revision"])
    require(set(edits) == {x["id"] for x in revised.values()}, "revision audit drift")
    revisions = {sid: r for sid, r in revised.items() if edits[r["id"]]["retained"]}
    pools = [approved(CONTROLS), approved(["transfer", "alternate"]), revisions]
    for pool in pools:
        usable.extend(r for sid, r in pool.items() if sid not in blocked)
    # Generated boilerplate can also cross folds. Quarantine that individual draft.
    interim, _ = gather(src, usable)
    before = check(interim)
    seen = {r["id"]: r for r in interim}
    avoid = set()
    for flag in before["comparisons"]:
        if flag["max_symbols"] < 80:
            continue
        candidates = [seen[flag[k]] for k in ("left", "right")]
        require(
            any(c["y"] and c["model"] != CODEX for c in candidates),
            "Cannot exclude a historical or fixed session draft here",
        )
        victim = min(
            (c for c in candidates if c["y"] and c["model"] != CODEX),
            key=lambda c: (SPLITS.index(c["split"]), c["id"]),
        )
        avoid.add(victim["receipt_id"])
    before["excluded_receipts"] = sorted(avoid)
    save(DATA / "generated_quarantine.json", before)
    usable = [r for r in usable if r["id"] not in avoid]
    docs, pairs = gather(src, usable)
    integrity(docs, pairs)
    after = check(docs)
    require(after["longest"] < 80, "cross-fold repeated passage")
    save(DATA / "passage_audit.json", after)
    docs = sorted(docs, key=lambda x: x["id"])
    pairs = sorted(pairs, key=lambda x: x["id"])
    if DOCS.exists():
        require(
            docs == list(read(DOCS)) and pairs == list(read(PAIRS)),
            "Frozen corpus would change. Use a fresh output directory.",
        )
    save_rows(DOCS, docs)
    save_rows(PAIRS, pairs)
    save_rows(
        DATA / "astra_pairs.jsonl.gz",
        (
            dict(
                source_id=x["source_id"], source=src[x["source_id"]], generated=x, task=tasks[x["source_id"]]
            )
            for x in direct
        ),
    )
    idx = {x["id"]: x for x in docs}
    save_rows(MATCHED, matched(pairs, idx))
    for split in SPLITS:
        save_rows(DATA / f"splits/{split}.jsonl.gz", (x for x in docs if x["split"] == split))
        save_rows(
            DATA / f"blind/{split}.jsonl.gz",
            ({k: x[k] for k in ("id", "text")} for x in docs if x["split"] == split),
        )
    stats = {}
    for s in (*SPLITS, "all"):
        d = [x for x in docs if s == "all" or x["split"] == s]
        ps = [x for x in pairs if s == "all" or x["split"] == s]
        stats[s] = dict(
            documents=len(d),
            sources=sum(x["y"] == 0 for x in d),
            groups=len({x["group"] for x in d}),
            pairs=len(ps),
            tracks=dict(Counter(p["track"] for p in ps)),
            model=dict(Counter(x["model"] or "historical" for x in d)),
            scope=dict(Counter(x["scope"] for x in d)),
            domain=dict(Counter(x["domain"] for x in d)),
        )
    stats["missing_source_ids"] = sorted(set(src) - {x["source_id"] for x in docs})
    stats["source_quarantine"] = sorted(blocked)
    stats["draft_quarantine"] = sorted(avoid)
    stats["rejected_session"] = [dict(id=r["id"], check=r["check"]) for r in direct if not r["accepted"]]
    save(DATA / "counts.json", stats)
    print(dump(stats["all"]))


if __name__ == "__main__":
    build()
