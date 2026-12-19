"""Matched desktop switches, feedback recovery, and pacing with train-only policies.

Only transiently read typed content. Never write characters, sentences, real app names or subject IDs.
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from .common import RAW, rng, row, summarize, uid, write


def events_for_user(z, name):
    grouped = defaultdict(list)
    with z.open(name) as fh:
        decoded = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        for r in csv.DictReader(decoded, delimiter="\t", quoting=csv.QUOTE_NONE):
            grouped[r["TEST_SECTION_ID"]].append(r)
    for section, keys in grouped.items():
        # Only simple copy typing, with editing operations that can be replayed exactly.
        if not keys or not keys[0].get("SENTENCE"):
            continue
        target = keys[0]["SENTENCE"].lower()
        typed, ops, times, kinds = [], [], [], []
        for k in keys:
            if k.get("KEYCODE") in {"16", "20"}:
                continue
            tick = k.get("PRESS_TIME") or ""
            if not tick.isdigit():
                break
            t = int(tick)
            letter = (k.get("LETTER") or "").lower()
            if k.get("KEYCODE") == "8" and typed:
                typed.pop()
                op, kind = "-", 2
            elif len(letter) == 1 and letter.isascii() and letter.isprintable():
                op = "+" if target[len(typed) : len(typed) + 1] == letter else "x"
                kind = 1 if letter.isspace() or not letter.isalpha() else 0
                typed.append(letter)
            else:
                break
            times.append(t)
            ops.append(op)
            kinds.append(kind)
        else:
            if "".join(typed) != (keys[0].get("USER_INPUT") or "").lower():
                continue
            gaps = np.diff(times)
            if len(gaps) < 25 or min(gaps) < 0 or max(gaps) > 10000:
                continue
            yield section, "".join(ops), gaps.tolist(), kinds[1:]


def typing_base(n_users=10000):
    out = []
    with zipfile.ZipFile(RAW / "keys.zip") as z:
        paths = sorted(f for f in z.namelist() if re.search(r"/\d+_keystrokes\.txt$", f))
        rng("typing-records").shuffle(paths)
        for k, file in enumerate(paths[:n_users]):
            if k % 1500 == 0:
                print("typing participants", k, "samples", len(out), flush=True)
            found = set()
            for sid, ops, gaps, kinds in events_for_user(z, file):
                idx = ops.find("x")
                args = ("keys.zip", uid(file, sid), "keys:" + file)
                if 0 <= idx < len(ops) - 12 and "repair" not in found:
                    out.append(
                        row(
                            "error-recovery",
                            *args,
                            {"ops": ops[idx + 1 : idx + 13]},
                            year=2018,
                            condition="after-first-mismatch",
                        )
                    )
                    found.add("repair")
                elif "pace" not in found and len(gaps) >= 42:
                    out.append(
                        row(
                            "interaction-pace",
                            *args,
                            {"ms": gaps[10:42], "kind": kinds[10:42]},
                            year=2018,
                            prefix=gaps[:10],
                        )
                    )
                    found.add("pace")
                if len(found) == 2:
                    break
    return out


def repair_states(ops):
    """Replay relative to the prefix just before the mismatch. '+' matches target, 'x' does not."""
    stack = [False]
    previous = "x"
    for i in range(len(ops) + 1):
        errors = min(3, stack.count(False))
        yield (errors, int(bool(stack and not stack[-1])), previous, min(3, i))
        if i < len(ops):
            previous = ops[i]
            if previous == "-":
                if stack:
                    stack.pop()
            else:
                stack.append(previous == "+")


def sample_counts(counts, rnd, power):
    items = sorted(counts)
    weights = [float(counts[v]) ** power for v in items]
    return rnd.choices(items, weights, k=1)[0]


def repairs(rows):
    policies = [defaultdict(Counter) for _ in range(5)]
    for r in rows:
        if r["split"] == "train":
            ops = r["human"]["ops"]
            for state, act in zip(repair_states(ops), ops):
                for i in range(5):
                    policies[i][state[:i]][act] += 1

    def policy(r, order, power):
        rnd = rng(r["case"], order, power)
        ops = ""
        for _ in range(12):
            context = list(repair_states(ops))[-1]
            for i in range(order, -1, -1):
                counts = policies[i][context[:i]]
                if sum(counts.values()) >= 30:
                    break
            ops += sample_counts(counts, rnd, power)
        return {"ops": ops}

    for r in rows:
        yield dict(
            r,
            model="repair-state-4",
            ai=policy(r, 4, 1),
            alt_model="repair-state-1",
            alternative=policy(r, 1, 1.35),
        )


def log_speed(prefix):
    return float(np.median(np.log1p(prefix)))


def pacing(rows):
    # Conditional autoregression on log intervals. A second policy resamples learned residuals.
    # The first ten observed intervals estimate speed, then both policies run open loop.
    def cov(base, prev, event, previous_kind):
        return [1.0, base, prev - base, float(event == 1), float(event == 2), float(previous_kind == 2)]

    x, y, strata = [], [], []
    for r in rows:
        if r["split"] != "train":
            continue
        prev, before, base = math.log1p(r["prefix"][-1]), -1, log_speed(r["prefix"])
        for ms, kind in zip(r["human"]["ms"], r["human"]["kind"]):
            x.append(cov(base, prev, kind, before))
            y.append(math.log1p(ms))
            strata.append(kind)
            prev, before = y[-1], kind
    x, y = np.asarray(x), np.asarray(y)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bank = [residual[np.array(strata) == k].tolist() for k in range(3)]
    sd = [float(np.std(group)) for group in bank]
    for r in rows:
        prefix = r.pop("prefix")

        def simulate(boot):
            rnd = rng(r["case"], boot)
            prev, before, base = math.log1p(prefix[-1]), -1, log_speed(prefix)
            result = []
            for event in r["human"]["kind"]:
                mu = float(np.dot(beta, cov(base, prev, event, before)))
                noise = rnd.choice(bank[event]) if boot else rnd.gauss(0, sd[event])
                ms = min(10000, max(0, round(math.exp(mu + noise) - 1)))
                prev, before = math.log1p(ms), event
                result.append(ms)
            return dict(ms=result, kind=r["human"]["kind"])

        yield dict(
            r,
            model="log-ar-resample",
            ai=simulate(True),
            alt_model="log-ar-gaussian",
            alternative=simulate(False),
        )


def app_sessions():
    """A task is a 24-switch window following 24 observed foreground apps. Split by participant."""
    with zipfile.ZipFile(RAW / "apps.zip") as z:
        members = sorted(f for f in z.namelist() if f.endswith(".csv"))
        rng("app-participants").shuffle(members)
        for n, name in enumerate(members):
            # Fixed quotas avoid a one-person development partition for this small dataset.
            split = "train" if n < 25 else "dev" if n < 30 else "cal" if n < 36 else "test"
            chunks, actions, last = [], [], None
            for line in z.read(name).decode("utf-8-sig", errors="replace").splitlines():
                parts = line.split("\t")
                if len(parts) != 4:
                    continue
                start, end, _, app = parts
                try:
                    stamp = datetime.strptime(start, "%Y/%m/%d %H:%M:%S")
                    finish = datetime.strptime(end, "%Y/%m/%d %H:%M:%S")
                except ValueError:
                    continue
                if finish.year >= 2022 or not app.strip():
                    continue
                if last is not None and not -3 <= (stamp - last).total_seconds() <= 1800:
                    chunks.append(actions)
                    actions = []
                last = finish
                if not actions or app != actions[-1]:
                    actions.append(app)
            chunks.append(actions)
            windows = [(i, j) for i, apps in enumerate(chunks) for j in range(0, len(apps) - 47, 48)]
            rng("app-sample", name).shuffle(windows)
            for i, j in windows[:100]:
                # Renumber by first appearance in this window. No app identities survive this step.
                labels = {}
                ids = [labels.setdefault(a, len(labels)) for a in chunks[i][j : j + 48]]
                yield row(
                    "desktop-workflow",
                    "apps.zip",
                    uid(name, i, j),
                    "apps:" + name,
                    dict(apps=ids[24:]),
                    year=2014,
                    split=split,
                    prefix=ids[:24],
                )


def app_rep(prefix):
    recency = list(dict.fromkeys(reversed(prefix)))
    features = (
        min(6, len(set(prefix[-12:]))),
        int(prefix[-1] == prefix[-3]),
        min(4, len(set(prefix[-6:]))),
        min(4, prefix[-12:].count(prefix[-1])),
    )
    return recency, features


def desktop():
    rows = list(app_sessions())
    policies = [defaultdict(Counter) for _ in range(5)]
    for r in rows:
        if r["split"] == "train":
            hist = list(r["prefix"])
            for a in r["human"]["apps"]:
                recency, key = app_rep(hist)
                target = recency.index(a) if a in recency else -1
                for i in range(5):
                    policies[i][key[:i]][target] += 1
                hist.append(a)
    for r in rows:
        prefix = r.pop("prefix")

        def simulate(order):
            rnd, hist = rng("apps", r["case"], order), list(prefix)
            for _ in range(24):
                recency, key = app_rep(hist)
                for i in range(order, -1, -1):
                    c = {k: v for k, v in policies[i][key[:i]].items() if k < len(recency) and k != 0}
                    if sum(c.values()) >= 50:
                        break
                rank = sample_counts(c, rnd, 1.0)
                hist.append(max(hist) + 1 if rank < 0 else recency[rank])
            return dict(apps=hist[24:])

        yield dict(
            r, model="recency-context", ai=simulate(4), alt_model="recency-global", alternative=simulate(0)
        )


if __name__ == "__main__":
    typing_tasks = typing_base()
    pairs = list(repairs([r for r in typing_tasks if r["domain"] == "error-recovery"]))
    pairs.extend(pacing([r for r in typing_tasks if r["domain"] == "interaction-pace"]))
    pairs.extend(desktop())
    summarize(pairs)
    write("work/workflows.jsonl.gz", pairs)
