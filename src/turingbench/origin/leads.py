"""Recover pre-2022 news-lead assessments and align span votes with published XSum text."""

from __future__ import annotations

import argparse
import csv
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

HUMAN = "Gold"
MODELS = ("PtGen", "TConvS2S", "TranS2S", "BERTS2S")
SOURCES = (HUMAN, *MODELS)
CATEGORIES = ("intrinsic", "extrinsic")
KEY = "leads"
HOME = DATA / "leads"
WORK = Path("work/leads")
ROOT = RAW / "xsum"
OUT = RESULTS / "leads"
CACHE = OUT / "reader"
VIEWS = ("native", "tokens")


def letters(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def unquote(s):
    return s.replace("\\'", "'").replace("\\n", "\n")


def locate(summary, text, start, end):
    """Account for the leading newline and the 13 reversed newline selections in the CSV."""
    s = unquote(summary)
    w = unquote(text)
    if not 0 <= start < end <= len(s) + 2 or end - start != len(w) or not w.strip():
        raise ValueError("Inconsistent marked span")
    if ("\n" + s + "\n")[start:end] == w:
        a, b = max(start - 1, 0), min(end - 1, len(s))
        repair = False
    elif start == 0 and w.endswith("\n") and s.endswith(w[:-1]):
        a, b = len(s) - len(w) + 1, len(s)
        repair = True
    else:
        raise ValueError("Cannot align marked span")
    if s[a:b].strip() != w.strip():
        raise ValueError("Unverified character range")
    return a, b, repair


def responses(prefix):
    with (ROOT / f"{prefix}_annotations_xsum_summaries.csv").open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def labels():
    by = defaultdict(dict)
    votes = defaultdict(lambda: defaultdict(list))
    checks = Counter()
    for r in responses("hallucination"):
        doc, system, worker = r["bbcid"], r["system"], r["worker_id"]
        key = doc, system
        if system not in SOURCES or worker not in ("wid_0", "wid_1", "wid_2"):
            raise ValueError("Unexpected assessor or system")
        s = by[doc].setdefault(system, r["summary"])
        if s != r["summary"]:
            raise ValueError("Inconsistent summary")
        tag = r["hallucination_type"]
        start = int(r["hallucinated_span_start"])
        end = int(r["hallucinated_span_end"])
        seq = votes[key][worker]
        if tag == "NULL" and start == end == -1:
            seq.append(None)
            checks["null"] += 1
            checks["null_with_text"] += int(r["hallucinated_span"] != "NULL")
        elif tag in CATEGORIES:
            a, b, repair = locate(s, r["hallucinated_span"], start, end)
            seq.append((tag, a, b))
            checks["marked"] += 1
            checks["anchored_at_end"] += int(repair)
        else:
            raise ValueError("Unexpected label")
    factual = defaultdict(dict)
    for r in responses("factuality"):
        doc, system, worker = r["bbcid"], r["system"], r["worker_id"]
        if system not in MODELS or worker in factual[doc, system]:
            raise ValueError("Unexpected second-stage reviewer")
        s = by[doc][system]
        if letters(s) != letters(r["summary"]):
            raise ValueError("Unmatched secondary review")
        checks["followup_records"] += 1
        checks["followup_same_after_unescape"] += int(unquote(s) == unquote(r["summary"]))
        factual[doc, system][worker] = r["is_factual"]
    checks["disagreements_between_mark_and_null"] = sum(
        None in v and any(v) for workers in votes.values() for v in workers.values()
    )
    checks["worker_summaries"] = sum(len(v) for v in votes.values())
    checks["followup_versions"] = len(factual)
    if len(by) != 500 or any(set(v) != set(SOURCES) for v in by.values()):
        raise ValueError("Missing XSum assignments")
    return by, votes, factual, checks


def classify(text, workers, followup):
    tokens = [m.span() for m in re.finditer(r"\S+", text)]
    out = {}
    for kind in CATEGORIES:
        spans = [[(v[1], v[2]) for v in seq if v and v[0] == kind] for seq in workers.values()]
        marked = [
            {i for i, (l, r) in enumerate(tokens) if any(a < r and b > l for a, b in seq)} for seq in spans
        ]
        votes = sum(bool(s) for s in spans)
        if any(bool(a) != bool(b) for a, b in zip(marked, spans, strict=True)):
            raise ValueError("Nonempty annotation did not touch a word")
        out[kind] = votes
        out[kind + "_shared"] = bool(len(marked) == 3 and set.intersection(*marked))
    if set(followup.values()) - {"yes", "no", "NULL"}:
        raise ValueError("Unexpected factuality label")
    return dict(
        out,
        workers=len(workers),
        mixed=any(None in seq and any(seq) for seq in workers.values()),
        followup={k: list(followup.values()).count(k) for k in ("yes", "no", "NULL")},
    )


def terms(s):
    from .writing import TOKEN

    return [t.lower() for t in TOKEN.findall(s)]


def novelty(article, summary):
    def hits(seq, k):
        return list(zip(*(seq[i:] for i in range(k))))

    context = terms(article)
    candidate = terms(summary)
    out = {"units": len(candidate)}
    for k, key in ((1, "new_terms"), (2, "new_pairs")):
        known = set(hits(context, k))
        pieces = hits(candidate, k)
        if not pieces:
            raise ValueError("Not enough word units")
        out[key] = sum(p not in known for p in pieces) / len(pieces)
    return out


def assemble():
    import pyarrow.parquet as pq

    from .public_text import norm, prior
    from .samples_text import clean, eligible

    by, votes, facts, checks = labels()
    docs = {}
    for row in pq.read_table(ROOT / "test.parquet", columns=["id", "document", "summary"]).to_pylist():
        if row["id"] in docs:
            raise ValueError("Duplicate news record")
        docs[row["id"]] = row
    checks["test_documents"] = len(docs)
    checks["annotated"] = len(by)
    seen, _ = prior()
    records = []
    jobs = []
    seen_humans = set()
    for doc, items in sorted(by.items()):
        human = letters(items[HUMAN])
        if doc not in docs or letters(docs[doc]["summary"]) != human:
            checks["not_verified"] += 1
            continue
        if not human or human in seen_humans:
            raise ValueError("Duplicate original")
        seen_humans.add(human)
        checks["verified"] += 1
        case = uid("source-lead", doc)
        scores = {}
        texts = {}
        for name, raw in items.items():
            text = unquote(raw)
            scores[name] = dict(
                **classify(text, votes[doc, name], facts.get((doc, name), {})),
                **novelty(docs[doc]["document"], text),
            )
            texts[name] = clean(text)
        complete = all(r["workers"] == 3 for r in scores.values())
        status = "included"
        if not complete:
            status = "incomplete"
        elif not all(map(eligible, texts.values())):
            status = "screened"
        elif any(uid("passage", norm(t)) in seen for t in texts.values()):
            status = "prior"
        else:
            jobs.append(dict(case=case, texts=texts))
        checks[status] += 1
        records.append(dict(case=case, complete=complete, detector=status, summary=scores))
    public = HOME / "observations.jsonl.gz"
    private = WORK / "eligible.jsonl.gz"
    write(public, sorted(records, key=lambda v: v["case"]))
    write(private, sorted(jobs, key=lambda v: v["case"]))
    save_json(
        HOME / "audit.json",
        dict(
            counts=dict(checks),
            published=sha256(public),
            private=sha256(private),
            files={k.name: sha256(k) for k in sorted(ROOT.iterdir()) if k.is_file()},
        ),
    )
    print(dict(checks), flush=True)


def records():
    path = HOME / "observations.jsonl.gz"
    meta = load_json(HOME / "audit.json")
    if sha256(path) != meta["published"]:
        raise ValueError("Invalid lead measurements")
    rows = list(read(path))
    if len(rows) != len({r["case"] for r in rows}) or len(rows) != meta["counts"]["verified"]:
        raise ValueError("Wrong number of news summaries")
    for r in rows:
        if set(r["summary"]) != set(SOURCES) or r["complete"] != all(
            a["workers"] == 3 for a in r["summary"].values()
        ):
            raise ValueError("Incomplete annotation data")
    return rows


def signature():
    from . import segments
    from .routes import ROUTES

    return dict(
        task="xsum-review-v1",
        method=segments.VERSION,
        reader=sha256(segments.ADAPTER / "adapter_model.safetensors"),
        source=sha256(HOME / "audit.json"),
        routes=sha256(ROUTES / "text.npy"),
        settings=sha256(ROUTES / "text.json"),
    )


def prepare():
    from . import segments, short_inputs
    from .fragments import tokenizer
    from .routes import text_route

    started = time.monotonic()
    folder = WORK / "eligible.jsonl.gz"
    meta = load_json(HOME / "audit.json")
    if sha256(folder) != meta["private"]:
        raise ValueError("Mismatched input")
    expected = {r["case"] for r in records() if r["detector"] == "included"}
    tasks = {}
    tok = tokenizer()

    def register(domain, problem):
        k = segments.key(domain, problem)
        tasks[k] = dict(domain=domain, query=problem)
        return k

    out = []
    for item in read(folder):
        case = item["case"]
        expected.remove(case)
        if set(item["texts"]) != set(SOURCES):
            raise ValueError("Missing versions")
        for name, text in item["texts"].items():
            views = {}
            for key, value in {"native": text, "tokens": " ".join(terms(text))}.items():
                proposal = text_route(value)[0]
                d = proposal["domain"]
                v, _ = short_inputs.record(value, d, tok, register, True)
                views[key] = dict(v, domain=d, confidence=proposal["probability"])
            out.append(dict(case=case, y=name, views=views))
    if expected:
        raise ValueError("Missing news items")
    short_inputs.publish_tasks(KEY, WORK / KEY, tasks, out, signature(), started)


def infer(device="cpu", batch=12, base=None):
    import torch

    from . import short_inputs
    from .direct import model_for

    torch.set_num_threads(4)
    model, codec = model_for(device, base)
    short_inputs.score(KEY, model, codec, device, batch, WORK, CACHE, signature())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("assemble", "prepare", "infer"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--base")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.stage == "assemble":
        assemble()
    elif args.stage == "prepare":
        prepare()
    else:
        infer(args.device, args.batch, args.base)
