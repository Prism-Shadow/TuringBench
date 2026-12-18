"""Constrained public evidence and two candidate label logits from a reasoning-capable decoder."""

from __future__ import annotations

import os
from pathlib import Path

from .catalog import ARTIFACTS, load_json, schema
from .evidence import BASE, BASE_REVISION, CUES, EMPTY, LABELS, eligible_codes, prompt

ADAPTER = ARTIFACTS / "adapter"
SYMBOLS = CUES + EMPTY + LABELS


def resolve_base(base=None):
    supplied = base or os.environ.get("TB_STUDENT")
    if supplied:
        path = Path(supplied).resolve(strict=True)
    else:
        path = Path(os.getenv("TB_MODELS", "models")) / BASE.split("/")[-1]
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(
                snapshot_download(
                    BASE,
                    revision=BASE_REVISION,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
                )
            )
    if (path / "meta.json").exists() and load_json(path / "meta.json")["sha"] != BASE_REVISION:
        raise ValueError("Wrong base snapshot")
    return path


def load_base(base=None, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = resolve_base(base)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    )
    model.to(device)
    return model, tok


def load_adapter(base=None, device="cuda", adapter=ADAPTER):
    from peft import PeftModel

    model, tok = load_base(base, device)
    wrapper = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
    return wrapper.merge_and_unload().eval(), tok


class Codec:
    prompt_limit = 512
    allowed = staticmethod(eligible_codes)
    weights = (1, 1, 1, 1, 3, 0.25)

    @staticmethod
    def selected(codes):
        return set(codes) - {EMPTY}

    def __init__(self, tok):
        self.tok = tok
        self.schemas = {}
        self.ids = {}
        for letter in SYMBOLS:
            ids = tok.encode(" " + letter, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in self.ids.values():
                raise ValueError("The pinned tokenizer must map each decision to its own token")
            self.ids[letter] = ids[0]
        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id

    def text(self, d, t):
        if d not in self.schemas:
            self.schemas[d] = schema(d)
        s = self.schemas[d]
        return prompt(t, s["label"], s["columns"])

    def encode(self, d, tables):
        return self.tok(
            [self.text(d, t) for t in tables],
            add_special_tokens=False,
            return_token_type_ids=False,
            return_attention_mask=False,
        )["input_ids"]

    def answer(self, codes):
        return [self.ids[c] for c in codes]

    def pad_left(self, seqs, device):
        import torch

        size = max(map(len, seqs))
        if size > self.prompt_limit:
            raise ValueError("Unexpected evidence prompt length")
        padded = [[self.pad] * (size - len(s)) + list(s) for s in seqs]
        inputs = torch.tensor(padded, dtype=torch.long, device=device)
        mask = (inputs != self.pad).long()
        return inputs, mask


def positions(mask):
    return (mask.cumsum(-1) - 1).clamp(min=0)


def decode(model, codec, problems, encoded, device):
    """Exactly four causally decoded evidence slots precede the origin logit.

    Only grounded column IDs of the correct sign and no repeats are allowed.
    The ordering inside a sign is predicted. Counts before masking audit the grammar.
    """
    import torch

    if len(problems) != len(encoded) or not problems:
        raise ValueError("Need one prompt per item")
    ids = codec.ids
    codes = [""] * len(problems)
    valid = [0] * len(problems)
    tokens, mask = codec.pad_left(encoded, device)
    cache = None
    with torch.inference_mode():
        for step in range(5):
            pos = positions(mask)
            result = model(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=pos if cache is None else pos[:, -1:],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = result.logits[:, -1, :]
            cache = result.past_key_values
            raw = logits.argmax(-1)
            if step == 4:
                a, b = (ids[c] for c in LABELS)
                out = torch.stack((logits[:, b].float() - logits[:, a].float(), raw.float()), dim=-1).tolist()
                return [
                    dict(codes=z, margin=float(pair[0]), valid=v + int(pair[1] in (a, b)))
                    for z, v, pair in zip(codes, valid, out)
                ]
            opts = CUES + EMPTY
            choice = logits[:, [ids[t] for t in opts]]
            # One sync per step. No reference target is supplied to the model.
            values = torch.cat([choice.float(), raw.unsqueeze(-1).float()], dim=1).tolist()
            next_tokens = []
            for i, (record, r) in enumerate(zip(problems, values)):
                legal = codec.allowed(record, codes[i])
                c = max(legal, key=lambda t: r[opts.index(t)])
                valid[i] += int(r[-1] in {ids[t] for t in legal})
                codes[i] += c
                next_tokens.append(ids[c])
            tokens = torch.tensor(next_tokens, device=device, dtype=torch.long)[:, None]
            mask = torch.cat([mask, torch.ones_like(tokens)], dim=-1)
            del logits, result
    raise RuntimeError("No label prediction")


def predict(model, codec, d, problems, device, batch_size=64):
    encoded = codec.encode(d, problems)
    ordering = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    results = [None] * len(ordering)
    for i in range(0, len(ordering), batch_size):
        indices = ordering[i : i + batch_size]
        batch = decode(model, codec, [problems[j] for j in indices], [encoded[j] for j in indices], device)
        for j, out in zip(indices, batch):
            results[j] = out
    return results
