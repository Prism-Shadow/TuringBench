"""Scientific supplement to desktop switching. Do not export event rows or per-developer results."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .catalog import RESULTS, save_json
from .common import RAW, SEED, uid
from .metrics import paired, rand

CACHE = Path("work/save-events")
ARCHIVE = RAW / "events.zip"
ACTION = ("open", "save", "close")
END = ("continue", "switch", "close", "other")
TYPE = re.compile(rb'"\$type"\s*:\s*"([^"]+)"')
MAX_GAP = 300


def event(raw, summary):
    # Other than the action, time and edit count, only opaque equality keys are needed.
    r = json.loads(raw)
    cls = r["$type"].split(",", 1)[0].rsplit(".", 1)[-1]
    if cls not in {"EditEvent", "DocumentEvent"}:
        return
    when = r.get("TriggeredAt")
    sid = r.get("IDESessionUUID")
    key = r.get("ActiveDocument") if cls == "EditEvent" else r.get("Document")
    if not (isinstance(key, str) and key.strip() and sid and when):
        summary["missing"] += 1
        return
    dt = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt.year < 2000 or dt.astimezone(timezone.utc).year >= 2022:
        summary["invalid_date"] += 1
        return
    if cls == "EditEvent":
        name = "edit"
    else:
        a = r["Action"]
        if a not in (0, 1, 2):
            summary["unknown_action"] += 1
            return
        name = ACTION[a]
    changes = max(0, min(10000, int(r.get("NumberOfChanges") or 0)))
    summary[name] += 1
    return sid, dt.timestamp(), name, key, changes


def sequence(events):
    """An opportunity begins at an edit. All policy inputs are fixed before observing the future."""
    last_time, previous, previous_doc = None, None, None
    last_save, opened, run = {}, {}, 0
    pending = None
    last_edit = None
    for t, name, key, count in sorted(events, key=lambda r: r[0]):
        if last_time is None or t - last_time > MAX_GAP:
            last_save, opened, run = {}, {}, 0
            previous = previous_doc = pending = last_edit = None
        if pending and t - pending["t"] <= MAX_GAP:
            if name == "save":
                if key == pending["doc"]:
                    pending["saved"] = 1
            else:
                if key != pending["doc"]:
                    end = "switch"
                elif name == "close":
                    end = "close"
                elif name == "edit":
                    end = "continue"
                else:
                    end = "other"
                yield pending["features"] + [END.index(end), pending["saved"]]
                pending = None
        elif pending:
            pending = None
        if name == "save":
            last_save[key] = t
        if name == "open":
            opened[key] = t
        if name == "edit":
            run = run + 1 if last_edit == key else 1
            v = [
                math.log1p(count),
                math.log1p(run),
                int(previous_doc == key),
                int(previous == "save"),
                int(previous == "edit"),
                int(previous == "open"),
                int(previous == "close"),
                math.log1p(t - last_time) if previous else -1,
                math.log1p(t - last_save[key]) if key in last_save else -1,
                math.log1p(t - opened[key]) if key in opened else -1,
            ]
            pending = {"t": t, "doc": key, "features": v, "saved": 0}
            last_edit = key
        if name == "close":
            last_save.pop(key, None)
            opened.pop(key, None)
        previous_doc, previous, last_time = key, name, t


def load_sessions(filename, summary, scratch):
    """Parse only edits and document events. Never publish session or document identifiers."""
    sessions = defaultdict(list)
    with ZipFile(ARCHIVE) as outer, tempfile.TemporaryFile(dir=scratch) as archive:
        with outer.open(filename) as stream:
            shutil.copyfileobj(stream, archive)
        archive.seek(0)
        with ZipFile(archive) as inner:
            for member in inner.infolist():
                if member.file_size > 3_000_000:
                    summary["too_large"] += 1
                    continue
                if not member.filename.endswith(".json"):
                    continue
                with inner.open(member) as f:
                    head = f.read(256)
                    first = TYPE.search(head)
                    if first is not None and not re.search(rb"\.(Edit|Document)Event(?:,|$)", first[1]):
                        continue
                    try:
                        sample = event(head + f.read(), summary)
                    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                        summary["malformed"] += 1
                        continue
                    if sample:
                        sessions[sample[0]].append(sample[1:])
    return sessions


def extract_one(filename):
    key = uid("kave-participant", filename)
    cache = CACHE / (key + ".npz")
    if cache.exists():
        return
    summary = Counter()
    sessions = load_sessions(filename, summary, CACHE)
    obs = np.array([r for seq in sessions.values() for r in sequence(seq)], dtype=float)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, x=obs, counts=json.dumps(dict(summary)))
    tmp.replace(cache)


def extract(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        names = [
            i for i in z.infolist() if i.filename.endswith(".zip") and not i.filename.startswith("__MACOSX")
        ]
    names = [i.filename for i in sorted(names, key=lambda t: -t.file_size)]
    print("nested user archives", len(names), flush=True)
    with mp.Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(extract_one, names, chunksize=1), 1):
            if i % 10 == 0:
                print("processed", i, len(names), flush=True)


def estimate():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    summary = Counter()
    users = []
    for f in sorted(CACHE.glob("*.npz")):
        with np.load(f, allow_pickle=False) as job:
            x = job["x"]
            summary.update(json.loads(str(job["counts"])))
        if len(x) < 20:
            summary["too_few_participant"] += 1
            continue
        # Limit domination by users with particularly long logging histories.
        if len(x) > 3000:
            x = x[np.sort(rand("save-cap", f.stem).choice(len(x), 3000, replace=False))]
        users.append(x)
    if len(users) < 10:
        raise ValueError("Not enough usable groups")
    z = np.concatenate(users)
    group = np.repeat(np.arange(len(users)), list(map(len, users)))
    folds = group % 5
    x = z[:, :-2]
    kind = z[:, -2].astype(int)
    y = z[:, -1].astype(int)
    preds = {name: np.zeros(len(y)) for name in ("tree", "linear", "base")}
    with threadpool_limits(1):
        for fold in range(5):
            eval_idx = folds == fold
            models = [
                HistGradientBoostingClassifier(
                    max_iter=85,
                    max_leaf_nodes=15,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=SEED,
                ),
                LogisticRegression(max_iter=800),
            ]
            for name, model in zip(("tree", "linear"), models):
                model.fit(x[~eval_idx], y[~eval_idx])
                preds[name][eval_idx] = model.predict_proba(x[eval_idx])[:, 1]
            preds["base"][eval_idx] = y[~eval_idx].mean()
    results = []
    for name, prob in preds.items():
        for j, end in enumerate((*END, "all")):
            idx = kind == j if end != "all" else np.ones(len(kind), bool)
            if idx.sum() < 10 or len(set(group[idx])) < 5:
                continue
            result = paired(group[idx], 1 - y[idx], 1 - prob[idx], ("save", name, end), tests=False)
            # Probabilities are conditional expectations, not literal binary events.
            for field in ("same", "ai_higher"):
                result.pop(field, None)
            result["brier"] = float(((y[idx] - prob[idx]) ** 2).mean())
            results.append(dict(policy=name, endpoint=end, **result))
    out = dict(opportunities=len(y), participants=len(users), audit=dict(summary), missed_save=results)
    save_json(RESULTS / "save-behavior.json", out)
    print("participants", len(users), "windows", len(y), "events", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--summarize-only", action="store_true")
    opt = p.parse_args()
    if not opt.summarize_only:
        extract(opt.workers)
    estimate()
