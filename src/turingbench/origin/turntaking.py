"""Observable next-speaker opportunities. Silence is absence of a turn, never an inferred intent."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import read, rng, row, summarize, uid, write
from .samples_text import clean, eligible, zitems

LINE = re.compile(r"^\[(\d+):(\d+)\] <([^>]+)> (.+)")
END = re.compile(
    r"(?i)\b(thanks?|thx|bye|cheers|good ?night|solved|fixed|never ?mind|got it|working now|that worked|resolved|you're welcome|np)\b"
)
BOT = re.compile("bot|ubotu|ubottu|chanserv|nickserv|ubuntulog|ubuntuforums|flood|automaton", re.I)
USER = re.compile(r"[\w|^~\-]+")
CONTENT = re.compile(r"[a-z]{4,}")


def parse(log):
    turns = []
    for i, l in enumerate(log.splitlines()):
        m = LINE.match(l)
        if not m or BOT.search(m[3]):
            continue
        text = clean(m[4])
        turns.append((i, int(m[1]) * 60 + int(m[2]), m[3].lower(), text))
    return turns


def opportunities():
    for f, text in zitems("irc.zip", r"^data/train/\d{4}-.*ascii\.txt$"):
        date = f.split("/")[-1][:10]
        log = parse(text)
        candidates = defaultdict(list)
        for i in range(22, len(log) - 1):
            ix, now, who, msg = log[i]
            prior = log[i - 22 : i]
            activity = Counter(a[2] for a in prior)
            if len(activity) < 3 or not eligible(msg) or not 4 <= len(msg) <= 230:
                continue
            mentioned = set(USER.findall(msg.lower())) & set(activity)
            close = bool(END.search(msg))
            q = "?" in msg
            if close:
                domain = "restraint"
            elif q and not mentioned:
                domain = "proactive-speaking"
            elif mentioned and not q:
                domain = "restraint"
            else:
                continue
            # Pick a single recently active, unaddressed participant using only prior turns.
            # Never consult the future speaker to decide whose opportunities count.
            active = [
                a
                for a in activity
                if a != who
                and a not in mentioned
                and activity[a] >= 2
                and (now - max(p[1] for p in prior if p[2] == a)) % 1440 <= 6
            ]
            if not active:
                continue
            focal = min(active, key=lambda a: next(k for k, p in enumerate(reversed(prior)) if p[2] == a))
            snippet = log[i - 6 : i + 1]
            if any(not eligible(p[3]) for p in snippet[-2:]):
                continue
            aliases = {focal: "YOU"}
            for _, _, author, _ in prior + [log[i]]:
                aliases.setdefault(author, "P" + str(len(aliases)))

            # No handle appears in prompts as a speaker tag. Strip addresses and links from content.
            def fmt(p):
                body = re.sub(r"(?i)https?://\S+|[\w.-]+@[\w.-]+|\d{4,}", "[…]", p[3])
                body = USER.sub(lambda a: aliases.get(a[0].lower(), a[0]), body)
                body = body[:150] if eligible(body) else "[…]"
                return aliases[p[2]] + ": " + body

            context = "\n".join(map(fmt, snippet))
            last = next(k for k, p in enumerate(reversed(prior), 1) if p[2] == focal)
            earlier = " ".join(p[3] for p in prior if p[2] == focal)
            overlap = bool(set(CONTENT.findall(msg.lower())) & set(CONTENT.findall(earlier.lower())))
            state = [
                int(q),
                int(close),
                int(bool(mentioned)),
                last,
                activity[focal],
                len(activity),
                int(overlap),
                len(msg),
                int(who in activity),
            ]
            # Same or following minute on the displayed clock. Actual elapsed time may approach 120 s.
            event = int(log[i + 1][2] == focal and (log[i + 1][1] - now) % 1440 <= 1)
            candidates[domain, focal].append((ix, context, state, event))
        for (domain, focal), windows in sorted(candidates.items()):
            if len(windows) < 4:
                continue
            for start in range(0, len(windows) - 3, 10):
                chunk = windows[start : start + 10]
                values = [a[3] for a in chunk]
                states = [a[2] for a in chunk]
                yield row(
                    domain,
                    "irc.zip",
                    uid(f, focal, start),
                    "irc:" + date,
                    dict(actions=values, state=states),
                    year=int(date[:4]),
                    prompts=[a[1] for a in chunk],
                )


def extract():
    rows = list(opportunities())
    summarize(rows)
    for domain in ("proactive-speaking", "restraint"):
        y = [v for r in rows if r["domain"] == domain for v in r["human"]["actions"]]
        print(domain, "opportunities", len(y), "speaking", sum(y))
    write("work/turns.jsonl.gz", rows)


def prompt_actions(rows, model_name, target):
    """Forced two-choice readout, symmetrising label order on each opportunity."""
    import torch

    from .common import dump
    from .generate import load_model

    torch.set_num_threads(4)
    model, tok, rev = load_model(model_name)
    prev = {r["case"] for r in read(target)} if target.exists() else set()
    labels = [tok.encode(v, add_special_tokens=False) for v in ["A", "B"]]
    if not all(len(v) == 1 for v in labels):
        raise ValueError(labels)
    sequences = []
    conditions = (
        "You are YOU in a busy multi-person chat. Decide whether you personally should take the very next turn. "
        "Everyone can respond. Prefer waiting if the exchange belongs to someone else or there is nothing useful to add. "
        "No explanations. Choose one letter only."
    )
    for r in rows:
        for j, context in enumerate(r["prompts"]):
            key = uid("opportunity", r["case"], j)
            for speak in (0, 1):
                options = ("A: speak now. B: wait.", "A: wait. B: speak now.")[speak]
                msg = f"{conditions}\n\n{context}\n\n{options}"
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                )["input_ids"]
                sequences.append((len(ids), key, speak, ids))
    partial = {}
    ids = [v[0] for v in labels]
    sequences.sort()
    with target.open("a", encoding="utf-8", newline="\n") as fp, torch.inference_mode():
        for i in range(0, len(sequences), 32):
            batch = sequences[i : i + 32]
            if all(item[1] in prev for item in batch):
                continue
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 900_000_000:
                torch.cuda.empty_cache()
            x = tok.pad({"input_ids": [item[3] for item in batch]}, return_tensors="pt", padding=True).to(
                "cuda"
            )
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float().cpu().tolist()
            for (_, key, speak, _), vals in zip(batch, logits):
                if key in prev:
                    continue
                margin = vals[speak] - vals[1 - speak]
                if key in partial:
                    m = 0.5 * (margin + partial.pop(key))
                    fp.write(dump(dict(case=key, margin=m, model=model_name, revision=rev)) + "\n")
                else:
                    partial[key] = margin
            if i % 1024 == 0:
                fp.flush()
                print(model_name, i, "/", len(sequences), flush=True)
    if partial:
        raise ValueError("incomplete paired decision readout")


def pair_actions(rows, target):
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression

    scores = {r["case"]: r["margin"] for r in read(target)}
    pairs = []
    for domain in ("proactive-speaking", "restraint"):
        sample = [r for r in rows if r["domain"] == domain]
        training = [
            (state, a)
            for r in sample
            if r["split"] == "train"
            for state, a in zip(r["human"]["state"], r["human"]["actions"])
        ]
        policy = LogisticRegression(max_iter=2000).fit(*zip(*training))
        for r in sample:
            r.pop("prompts")
            state = r["human"]["state"]
            p = [float(expit(scores[uid("opportunity", r["case"], j)])) for j in range(len(state))]
            p2 = policy.predict_proba(state)[:, 1]
            rnd = rng("take", r["case"])
            noise = [rnd.random() for _ in state]

            def roll(probs):
                return dict(state=state, actions=[int(x < y) for x, y in zip(noise, probs)])

            pairs.append(
                dict(r, model="q25-choice", ai=roll(p), alt_model="turn-logit", alternative=roll(p2))
            )
    summarize(pairs)
    write("work/turntaking.jsonl.gz", pairs)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("extract", "predict", "pair"))
    stage = p.parse_args().stage
    if stage == "extract":
        extract()
    else:
        tasks = list(read("work/turns.jsonl.gz"))
        path = Path("work/turn-q25.jsonl")
        if stage == "predict":
            prompt_actions(tasks, "q25", path)
        else:
            pair_actions(tasks, path)
