"""Reconstruct retained user and GPT-3 text from 2021 CoAuthor Quill deltas.

Original prompts, free text, personal identifiers and exact event dates stay private.
Whole sessions and their consecutive windows are outside every fit and calibration.
"""

from __future__ import annotations

import csv
import json
import statistics
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .catalog import DATA, RESULTS, save_json, schema, sha256, vector
from .common import RAW, read, uid, write
from .writing import TOKEN, features

FOLDER = RAW / "coauthor"
PRIVATE = Path("work/coauthor.jsonl.gz")
PUBLIC = DATA / "coauthor.jsonl.gz"
AUDIT = RESULTS / "coauthor-inputs.json"
DOMAINS = {"metadata": "fiction", "argumentative": "personal-essay"}
SIZE = 64
PROMPT, PERSON, SYSTEM = 0, 1, 2


class BadLog(ValueError):
    pass


class Draft:
    def __init__(self, prompt):
        self.bytes = bytearray(prompt.encode("utf-16-le"))
        self.origins = bytearray(len(self.bytes) // 2)
        self.embeds = 0
        self.gross = Counter()
        self.inserted = Counter()

    def apply(self, ops, origin):
        """Quill retains and deletes count UTF-16 code units, not Python characters."""
        pos = 0
        for op in ops:
            names = set(op) - {"attributes"}
            if len(names) != 1:
                raise BadLog("malformed change")
            name = names.pop()
            value = op[name]
            if name == "insert" and isinstance(value, str):
                data = value.encode("utf-16-le", errors="surrogatepass")
                n = len(data) // 2
                self.bytes[2 * pos : 2 * pos] = data
                self.origins[pos:pos] = bytes([origin]) * n
                self.gross[origin] += len(value)
                self.inserted[origin] += sum(not ch.isspace() for ch in value)
                pos += n
            elif name == "insert" and isinstance(value, dict) and set(value) == {"image"}:
                # Quill embeds occupy exactly one unit. Never dereference, decode or retain the asset.
                self.bytes[2 * pos : 2 * pos] = "\ufffc".encode("utf-16-le")
                self.origins.insert(pos, PROMPT)
                self.embeds += 1
                pos += 1
            elif (
                name in {"delete", "retain"} and type(value) is int and 0 <= value <= len(self.origins) - pos
            ):
                if name == "delete":
                    del self.bytes[2 * pos : 2 * (pos + value)]
                    del self.origins[pos : pos + value]
                else:
                    pos += value
            else:
                raise BadLog("unrecognized operation or invalid UTF16 range")

    def body(self):
        try:
            raw = self.bytes.decode("utf-16-le")
        except UnicodeError as err:
            raise BadLog("malformed UTF16") from err
        content, labels = [], bytearray()
        i = 0
        for ch in raw:
            tag = self.origins[i]
            i += 1
            if ord(ch) > 65535:
                if self.origins[i] != tag:
                    raise BadLog("split surrogate")
                i += 1
            if tag != PROMPT:
                content.append(ch)
                labels.append(tag)
        if i != len(self.origins):
            raise BadLog("text origin mismatch")
        return "".join(content), labels


def replay(lines, record):
    count = selected = insertions = 0
    doc = None
    seen = Counter()
    for b in lines:
        v = json.loads(b)
        if int(v["eventNum"]) != count:
            raise BadLog("event number mismatch")
        t = datetime.fromtimestamp(int(v["eventTimestamp"]) * 0.001, timezone.utc)
        if t.year != 2021:
            raise BadLog("timestamp outside 2021")
        count += 1
        name, source = v["eventName"], v["eventSource"]
        if count == 1:
            if name != "system-initialize" or not v["currentDoc"]:
                raise BadLog("missing prompt")
            doc = Draft(v["currentDoc"])
            continue
        if v["currentDoc"]:
            seen["extra_snapshot"] += 1
        if name == "suggestion-select":
            selected += 1
        change = v["textDelta"]
        if not change:
            continue
        if source not in {"api", "user"} or name not in {"text-insert", "text-delete"}:
            raise BadLog("unexpected edit category")
        if source == "api" and any("insert" in op for op in change["ops"]):
            insertions += 1
        doc.apply(change["ops"], SYSTEM if source == "api" else PERSON)
    if count != int(record["num_event"]):
        raise BadLog("log length mismatch")
    if selected != int(record["num_selected"]):
        raise BadLog("metadata vs selection mismatch")
    if insertions != selected:
        raise BadLog("selection vs insertion mismatch")
    if doc is None:
        raise BadLog("empty log")
    text, labels = doc.body()
    return (
        text,
        labels,
        dict(
            events=count,
            selections=selected,
            embeds=doc.embeds,
            gross_api=doc.gross[SYSTEM],
            gross_user=doc.gross[PERSON],
            user_input=doc.inserted[PERSON],
            api_input=doc.inserted[SYSTEM],
            **seen,
        ),
    )


def portion(text, tags):
    if len(text) != len(tags) or PROMPT in tags:
        raise BadLog("unlabelled material")
    weights = Counter(t for t, c in zip(tags, text, strict=True) if not c.isspace())
    if not weights:
        raise BadLog("empty output")
    return dict(chars=sum(weights.values()), api=weights[SYSTEM])


def windows(text, tags, size=SIZE):
    matches = list(TOKEN.finditer(text))
    for j in range(0, len(matches) - size + 1, size):
        start = matches[j].start()
        end = matches[j + size - 1].end()
        yield text[start:end], tags[start:end]


def data():
    rows = {}
    for file, d in DOMAINS.items():
        with (FOLDER / (file + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = r["session_id"]
                if (
                    k in rows
                    or not r["worker_id"]
                    or datetime.strptime(r["timestamp"].split()[0], "%m/%d/%Y").year != 2021
                ):
                    raise ValueError("Unexpected date, empty group or duplicate session")
                rows[k] = dict(r, domain=d)
    return rows


def extract():
    index = data()
    missing = Counter()
    writers = {q["worker_id"] for q in index.values()}
    # Use anonymous integers in place of worker handles.
    order = {k: i for i, k in enumerate(sorted(writers, key=lambda t: uid("coauthor-group", t)))}
    rows = []
    with zipfile.ZipFile(FOLDER / "sessions.zip") as z:
        entries = {Path(q).stem: q for q in z.namelist() if q.endswith(".jsonl")}
        if len(entries) != len([1 for q in z.namelist() if q.endswith(".jsonl")]):
            raise ValueError("Repeated sessions in archive")
        for j, (key, r) in enumerate(sorted(index.items())):
            if j % 200 == 0:
                print("session", j, len(index), dict(missing), flush=True)
            if key not in entries:
                missing["session absent"] += 1
                continue
            try:
                with z.open(entries[key]) as f:
                    text, tags, counts = replay(f, r)
                whole = portion(text, tags)
                if whole["api"] > counts["api_input"] or whole["chars"] - whole["api"] > counts["user_input"]:
                    raise BadLog("retained exceeds inserted")
                samples = [dict(**portion(t, a), text=t) for t, a in windows(text, tags)]
                if not samples or len(text) > 20000:
                    raise BadLog("length out of range")
                rows.append(
                    dict(
                        case=uid("coauthor", key),
                        group=order[r["worker_id"]],
                        year=2021,
                        domain=r["domain"],
                        sessions=dict(**counts, archived_user_pct=float(r["written_by_human"])),
                        full=dict(**whole, text=text),
                        windows=samples,
                    )
                )
            except BadLog as err:
                missing[str(err)] += 1
    rows.sort(key=lambda x: x["case"])
    if len(rows) + sum(missing.values()) != len(index):
        raise ValueError("Incomplete accounting")
    write(PRIVATE, rows)
    meta = dict(
        metadata=len(index),
        groups=len(order),
        excluded_logs=dict(missing),
        archive_without_metadata=len(set(entries) - set(index)),
        parsed=len(rows),
        sessions_in_archive=len(entries),
        sha256=sha256(PRIVATE),
    )
    save_json(PRIVATE.with_suffix(".json"), meta)
    print(meta, flush=True)


def prepare():
    from .catalog import load_json

    meta = load_json(PRIVATE.with_suffix(".json"))
    if meta.pop("sha256") != sha256(PRIVATE):
        raise ValueError("Changed logs")
    rows = list(read(PRIVATE))
    report = {}
    for d in DOMAINS.values():
        cases = [v for v in rows if v["domain"] == d]
        columns = schema(d)["columns"]
        diff = []
        all_keystrokes = []
        for r in cases:
            main = r["full"]
            diff.append(abs(r["sessions"]["archived_user_pct"] - 100 * (1 - main["api"] / main["chars"])))
            details = r["sessions"]
            ratio = details["gross_user"] / (details["gross_user"] + details["gross_api"])
            all_keystrokes.append(abs(details["archived_user_pct"] - 100 * ratio))
            for obs in [main, *r["windows"]]:
                obs["x"] = vector(columns, features(obs.pop("text")))
        report[d] = dict(
            sessions=len(cases),
            groups=len({v["group"] for v in cases}),
            windows=sum(len(v["windows"]) for v in cases),
            events=sum(v["sessions"]["events"] for v in cases),
            ignored_embeds=sum(v["sessions"]["embeds"] for v in cases),
            gross_input_gap_pp=dict(
                median=statistics.median(all_keystrokes),
                max=max(all_keystrokes),
                within_half=sum(v <= 0.50000001 for v in all_keystrokes),
            ),
            selected=sum(v["sessions"]["selections"] for v in cases),
            api_input=sum(v["sessions"]["api_input"] for v in cases),
            api_retained=sum(v["full"]["api"] for v in cases),
            user_inserted=sum(v["sessions"]["user_input"] for v in cases),
            user_retained=sum(v["full"]["chars"] - v["full"]["api"] for v in cases),
            abs_gap_pp=dict(
                median=statistics.median(diff),
                max=max(diff),
                mean=statistics.mean(diff),
                within1=sum(t <= 1 for t in diff),
                within5=sum(t <= 5 for t in diff),
            ),
        )
    write(PUBLIC, rows)
    save_json(AUDIT, dict(**meta, domains=report, digest=sha256(PUBLIC)))
    print(report)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "prepare"])
    args = p.parse_args()
    {"extract": extract, "prepare": prepare}[args.stage]()
