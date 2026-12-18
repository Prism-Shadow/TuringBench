"""Position-balanced next-action prediction with two frozen instruction models."""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
from scipy.special import softmax

from .agent_inputs import ALPHA, HOME, POLICIES, PREFIX, PROMPTS
from .catalog import load_json, sha256
from .common import dump, read, rng, uid
from .inventory import INDEX

REVISION = "actions-v1"
OUTPUT = HOME / "actions"


def revision(model):
    return load_json(INDEX / "models.json")[model]["sha"]


def query(r):
    return {k: r[k] for k in ("case", "index", "text", "options")}


def format_choice(body, options, order):
    table = "\n".join(f"{ALPHA[i]}. {options[j]}" for i, j in enumerate(order))
    return f"{PREFIX}\n{body}\n{table}\nOne letter:"


def prepare(r):
    n = len(r["options"])
    if not 1 <= n <= len(ALPHA):
        raise ValueError("Bad number of actions")
    order = list(range(n))
    rng("choice", r["case"], r["index"]).shuffle(order)
    return [(perm, format_choice(r["text"], r["options"], perm)) for perm in (order, order[::-1])]


def combine(votes):
    if len(votes) != 2:
        raise ValueError("Need both permutations")
    aligned = []
    mass = []
    for perm, p, legal_mass in votes:
        aligned.append(np.array(p)[np.argsort(perm)])
        mass.append(legal_mass)
    prob = softmax(np.mean(aligned, axis=0))
    if not np.isfinite(prob).all() or min(mass) < 0 or max(mass) > 1.00001:
        raise ValueError("Bad action scores")
    choice = int(prob.argmax())
    return dict(
        choice=choice,
        prob=[round(float(x), 8) for x in prob],
        mass=round(float(np.mean(mass)), 8),
        agrees=int(aligned[0].argmax() == aligned[1].argmax()),
    )


class Policy:
    def __init__(self, name, budget=5200):
        from .generate import load_model

        self.model, self.tok, self.sha = load_model(name)
        if revision(name) != self.sha:
            raise ValueError("Unexpected checkpoint")
        self.name = name
        self.budget = budget
        self.letters = []
        for c in ALPHA:
            t = self.tok.encode(c, add_special_tokens=False)
            if len(t) != 1 or t[0] in self.letters:
                raise ValueError("Token mapping changes the choice set")
            self.letters.extend(t)

    def scores(self, messages):
        import torch

        inputs = []
        for i, text in enumerate(messages):
            idx = self.tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
            )["input_ids"]
            if len(idx) > 4096:
                raise ValueError("Oversized context")
            inputs.append((len(idx), i, idx))
        out = [None] * len(inputs)
        inputs.sort()
        offset = 0
        with torch.inference_mode():
            while offset < len(inputs):
                end = offset + 1
                while (
                    end < len(inputs)
                    and end - offset < 32
                    and (end + 1 - offset) * inputs[end][0] <= self.budget
                ):
                    end += 1
                batch = inputs[offset:end]
                encoded = self.tok.pad(
                    {"input_ids": [v for _, _, v in batch]}, padding=True, return_tensors="pt"
                ).to("cuda")
                logits = self.model(**encoded, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                q = logits[:, self.letters] - logits.logsumexp(-1, keepdim=True)
                for (_, i, _), row in zip(batch, q.cpu().numpy(), strict=True):
                    out[i] = row
                offset = end
        # Context lengths change at every step. Release unused CUDA buffers between
        # calls so otherwise identical batches do not spill into shared memory on WDDM.
        if inputs:
            del encoded, logits, q
            torch.cuda.empty_cache()
        return out

    def __call__(self, rows):
        if not rows:
            return []
        prompts = [job for r in rows for job in prepare(r)]
        scores = self.scores([text for _, text in prompts])
        votes = []
        for (perm, _), v in zip(prompts, scores, strict=True):
            lp = v[: len(perm)]
            votes.append((perm, lp, np.exp(lp.astype(float)).sum()))
        return [combine(votes[i : i + 2]) for i in range(0, len(votes), 2)]


def stamp(model, inputs):
    return uid(REVISION, revision(model), PREFIX, inputs)


def static_path(model):
    return OUTPUT / (model + "-choices.jsonl")


def static(policy):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = static_path(policy.name)
    partial = list(read(path)) if path.exists() else []
    rows = list(read(PROMPTS))
    key = stamp(policy.name, sha256(PROMPTS))
    for i, r in enumerate(partial):
        if key != r["version"] or i != r["offset"]:
            raise ValueError("Stale decision run")
    print("loaded", len(partial), "of", len(rows), flush=True)
    started = time.perf_counter()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for i in range(len(partial), len(rows), 256):
            batch = rows[i : i + 256]
            choices = policy([query(v) for v in batch])
            for j, v in enumerate(choices, i):
                f.write(dump(dict(version=key, offset=j, **v)) + "\n")
            f.flush()
            print(
                policy.name,
                "static",
                i + len(batch),
                len(rows),
                round(time.perf_counter() - started, 1),
                flush=True,
            )


def smoke():
    from .agent_worlds import grid, nav

    rows = list(read(PROMPTS))
    print("static", Counter(v["domain"] for v in rows), flush=True)
    for r in rows:
        jobs = prepare(query(r))
        assert sorted(jobs[0][0]) == sorted(jobs[1][0])

    def first(rows):
        return [dict(choice=0, mass=1, agrees=1, prob=[1.0] + [0.0] * (len(v["options"]) - 1)) for v in rows]

    nav(first, True)
    grid(first, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["static", "nav", "grid", "all", "smoke"])
    parser.add_argument("--model", choices=POLICIES, default=POLICIES[0])
    parser.add_argument("--budget", type=int, default=5200)
    args = parser.parse_args()
    if args.stage == "smoke":
        smoke()
    else:
        from threadpoolctl import threadpool_limits

        from .agent_worlds import grid, nav

        with threadpool_limits(1):
            policy = Policy(args.model, args.budget)
            for task in (static, nav, grid):
                if args.stage in {"all", task.__name__}:
                    task(policy)
