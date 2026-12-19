"""Greedy, grammar-constrained visual generation. Publication contains no input pixels."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from PIL import Image

from .blind import inputs, load
from .common import dump, read
from .vision_tasks import (
    ABC,
    DOMAINS,
    GENERATORS,
    HOME,
    PRINT,
    SYSTEM,
    arrange,
    fingerprint,
    order,
    requests,
)


def request(q, sheet):
    return (
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": q["prompt"]}, {"type": "image"}]},
        ],
        [sheet],
    )


class Grammar:
    """Accumulate unconstrained probability on legal choices separately from forced delimiters."""

    def __init__(self, tok, d, n):
        self.layout = d in PRINT
        self.n = n
        self.trace = []
        self.choices = []
        self.nl = self.single(tok, "\n")
        self.steps = 3 * n - 1 if self.layout else n
        if self.layout:
            self.letters = "012345678"
            self.initial = self.later = [self.single(tok, c) for c in self.letters]
        else:
            self.letters = ABC[1 : n + 1]
            self.initial = [self.single(tok, c) for c in self.letters]
            self.later = [self.single(tok, " " + c) for c in self.letters]
        if len(set(self.initial)) != len(self.letters) or len(set(self.later)) != len(self.letters):
            raise ValueError("Ambiguous output symbol")

    @staticmethod
    def single(tok, text):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("Incompatible tokenizer")
        return ids[0]

    def __call__(self, input_ids, scores):
        import torch

        step = len(self.choices)
        masked = torch.full_like(scores, -torch.inf)
        if self.layout and step % 3 == 2:
            masked[:, self.nl] = 0
            self.choices.append(None)
            return masked
        pool = self.initial if not step else self.later
        logits = scores[:, pool].float()
        if not self.layout:
            for item in self.choices:
                logits.scatter_(1, item[:, None], -torch.inf)
        # HF greedy generation breaks ties by vocabulary ID. The token for " C"
        # can precede the token for " B", so the option array has a different
        # tie order. Update the exclusion list using the exact emitted ID.
        masked[:, pool] = logits.to(scores.dtype)
        output = masked.argmax(dim=-1, keepdim=True)
        indices = (torch.as_tensor(pool, device=scores.device)[None, :] == output).long().argmax(dim=-1)
        self.choices.append(indices)
        full = scores.float()
        mass = (logits.logsumexp(-1) - full.logsumexp(-1)).exp()
        legal = logits.max(-1).values == full.max(-1).values
        self.trace.append(torch.stack([mass, legal.float()], dim=1))
        return masked

    def result(self, tail):
        import torch

        if len(self.choices) != self.steps or tail.shape[1] != self.steps:
            raise ValueError("Incomplete selection")
        selected = torch.stack([t for t in self.choices if t is not None], dim=1).tolist()
        quality = torch.stack(self.trace, dim=1)
        if not torch.isfinite(quality).all():
            raise ValueError("Invalid probabilities")
        for symbols, ids, q in zip(selected, tail.tolist(), quality.tolist(), strict=True):
            encoded = [(self.initial if not i else self.later)[v] for i, v in enumerate(symbols)]
            if self.layout:
                encoded = [self.nl if i % 3 == 2 else encoded[i - i // 3] for i in range(self.steps)]
            if encoded != ids:
                raise ValueError("Generation mismatch")
            yield dict(
                code="".join(self.letters[j] for j in symbols),
                mass=[round(row[0], 8) for row in q],
                valid=[bool(row[1]) for row in q],
            )


def answer(model, processor, device, d, n, group):
    import torch
    from transformers import GenerationConfig, LogitsProcessorList

    tok = processor.tokenizer
    grammar = Grammar(tok, d, n)
    batch = inputs(processor, group, True)
    vec = {
        k: v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
        for k, v in batch.items()
    }
    config = GenerationConfig(
        max_new_tokens=grammar.steps,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    with torch.inference_mode():
        seq = model.generate(**vec, generation_config=config, logits_processor=LogitsProcessorList([grammar]))
        return list(grammar.result(seq[:, vec["input_ids"].shape[1] :]))


def destination(d, generator):
    return HOME / f"answers-{d}-{generator}.jsonl"


def existing(d, generator, jobs):
    path = destination(d, generator)
    done = {}
    if not path.is_file():
        return done
    for r in read(path):
        key = r["case"], r["mode"]
        if key in done or key not in jobs:
            raise ValueError("Stale or repeated visual request")
        q = jobs[key][1]
        if fingerprint(q, generator) != r["request"]:
            raise ValueError("Prompt, model or sheet changed")
        if len(r["code"]) != len(r["mass"]) or len(r["code"]) != len(r["valid"]):
            raise ValueError("Incomplete decoding diagnostics")
        arrange(d, r["code"], order(key[0], q["n"], key[1]))
        done[key] = r
    return done


def run(opt):
    model, processor, _ = load(opt.model, opt.device)
    if opt.smoke:
        for d, n in [("poster", 2), ("storyboard", 4)]:
            q = {"prompt": "Select a valid sequence for this blank diagnostic input."}
            fixture = request(q, Image.new("RGB", (112, 112), "white"))
            result = answer(model, processor, opt.device, d, n, [fixture, fixture])
            for r in result:
                arrange(d, r["code"], order("dry", n, 0))
            print(d, len(result), flush=True)
        return
    for d in opt.domains or DOMAINS:
        tasks = {(q["case"], q["mode"]): (path, q) for path, q in requests(d)}
        done = existing(d, opt.model, tasks)
        groups = defaultdict(list)
        for k, (path, q) in tasks.items():
            if k not in done:
                groups[q["n"]].append((path, q))
        remaining = opt.limit or len(tasks)
        t = time.perf_counter()
        with destination(d, opt.model).open("a", encoding="utf-8", newline="\n") as out:
            for n, values in sorted(groups.items()):
                for i in range(0, len(values), opt.batch):
                    parts = values[i : i + min(remaining, opt.batch)]
                    problems = []
                    for path, q in parts:
                        with Image.open(path) as image:
                            problems.append(request(q, image.convert("RGB")))
                    predictions = answer(model, processor, opt.device, d, n, problems)
                    for (_, q), r in zip(parts, predictions, strict=True):
                        record = dict(case=q["case"], mode=q["mode"], request=fingerprint(q, opt.model), **r)
                        out.write(dump(record) + "\n")
                        out.flush()
                        done[q["case"], q["mode"]] = record
                        if len(done) % 50 == 0 or len(done) in (1, len(tasks)):
                            print(
                                d,
                                opt.model,
                                len(done),
                                len(tasks),
                                round(time.perf_counter() - t, 1),
                                flush=True,
                            )
                    remaining -= len(parts)
                    if remaining <= 0:
                        break
                if remaining <= 0:
                    break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=GENERATORS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--domains", nargs="+", choices=DOMAINS)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
