"""Shared tokenizer and causal audit of short Chinese evidence. Only the evidence prefix is forced."""

from __future__ import annotations

import math

from . import counts as c
from .decoder import Codec, positions

BOUND = 512
PROJECT = 384


class Chinese:
    prompt_limit = BOUND
    pad_left = Codec.pad_left

    def __init__(self, tok):
        self.tok = tok
        labels = [tok.encode(name, add_special_tokens=False) for name in c.CHOICES]
        if any(len(v) != 1 for v in labels) or len(set(z[0] for z in labels)) != 2:
            raise ValueError("Expected two distinct one-token choices")
        self.ids = tuple(z[0] for z in labels)
        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id
        if self.eos is None or self.pad is None or len(set((*self.ids, self.eos, self.pad))) != 4:
            raise ValueError("Missing or ambiguous reserved token")

    def encode(self, pairs):
        if not pairs:
            return []
        flat = self.tok(
            [v for pair in pairs for v in pair],
            add_special_tokens=False,
            return_token_type_ids=False,
            return_attention_mask=False,
        )["input_ids"]
        out = []
        for x, y in zip(flat[::2], flat[1::2], strict=True):
            if (
                not x
                or not y
                or len(x) + len(y) + 1 > BOUND
                or self.pad in x
                or self.pad in y
                or self.eos in y
            ):
                raise ValueError("Unexpected Chinese response encoding")
            out.append((list(x), list(y)))
        return out


def predictions(model, codec, questions, device, *, audit=None):
    """Question = (prompt IDs, verified evidence IDs). No true origin token may be supplied.

    In one causal forward pass, inspect each unrestricted next-token argmax under the
    corrected prefix. Use the final hidden state to read the two unnormalized origin logits.
    Nothing emitted by the model is turned into an unchecked quantitative claim.
    """
    import torch

    if not questions or any(not x or not y for x, y in questions):
        raise ValueError("Missing prompt or evidence")
    if audit is None:
        audit = [True] * len(questions)
    if len(questions) != len(audit):
        raise ValueError("Mismatched audit requests")
    backbone = model.get_base_model() if hasattr(model, "get_base_model") else model
    inputs, mask = codec.pad_left([x + y for x, y in questions], device)
    with torch.inference_mode():
        hidden = backbone.model(
            input_ids=inputs, attention_mask=mask, position_ids=positions(mask), use_cache=False
        ).last_hidden_state
        logits = backbone.lm_head(hidden[:, -1, :])
        h, a = codec.ids
        choice = logits.argmax(dim=-1)
        margin = logits[:, a].float() - logits[:, h].float()
        # Align each logit to the token one position to its right; the last state reads origin.
        lengths = [len(y) if flag else 0 for (_, y), flag in zip(questions, audit, strict=True)]
        maximum = max(lengths)
        mismatch = torch.zeros(len(questions), dtype=torch.long, device=device)
        if maximum:
            trailing = hidden[:, -maximum - 1 : -1, :]
            guess = torch.cat(
                [
                    backbone.lm_head(section).argmax(dim=-1)
                    for section in trailing.reshape(-1, trailing.size(-1)).split(PROJECT)
                ]
            )
            expected = inputs[:, -maximum:]
            offsets = torch.arange(maximum, 0, -1, device=device)
            use = offsets[None, :] <= torch.tensor(lengths, device=device)[:, None]
            mismatch = ((guess.view_as(expected) != expected) & use).sum(dim=1)
        data = torch.stack([margin, choice.float(), mismatch.float()], dim=-1).tolist()
        if not all(math.isfinite(z[0]) for z in data):
            raise ValueError("Non-finite origin margin")
    return [
        dict(
            margin=score,
            choice=codec.ids.index(int(code)) if int(code) in codec.ids else None,
            corrections=int(errors) if n else None,
            tokens=n,
        )
        for (score, code, errors), n in zip(data, lengths, strict=True)
    ]


def greedy(model, codec, questions, device, limit=144, *, prompts=None):
    """Actual incremental, unforced token selection. Do not store free-form generations."""
    import torch

    if not questions or any(len(y) + 2 > limit for _, y in questions):
        raise ValueError("Free generation budget below reference length")
    tokens, mask = codec.pad_left([x for x, _ in questions], device)
    cache = None
    out = []
    with torch.inference_mode():
        done = torch.zeros(len(questions), dtype=torch.bool, device=device)
        for i in range(limit):
            pos = positions(mask)
            result = model(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=pos if cache is None else pos[:, -1:],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = result.past_key_values
            selected = result.logits[:, -1, :].argmax(-1)
            tokens = torch.where(done, codec.eos, selected)[:, None]
            out.append(tokens)
            done = done | (selected == codec.eos)
            mask = torch.cat((mask, torch.ones_like(tokens)), dim=1)
            del result
            if i % 8 == 7 and bool(done.all()):
                break
    rows = []
    for (_, gold), codes in zip(questions, torch.cat(out, dim=1).tolist(), strict=True):
        stopped = codec.eos in codes
        if stopped:
            codes = codes[: codes.index(codec.eos)]
        exact = codes[: len(gold)] == gold
        valid = bool(codes and codes[-1] in codec.ids)
        # In addition to token matches, check the complete decoded prefix. BPE is not one-to-one.
        expected = codec.tok.decode(gold, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        actual = codec.tok.decode(codes, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        choice = codec.ids.index(codes[-1]) if valid else None
        parsed = valid and actual.endswith("\n来源判断　" + c.CHOICES[choice])
        text_exact = valid and actual == expected + c.CHOICES[choice]
        rows.append(
            dict(
                exact=exact,
                choice=choice if parsed else None,
                text_exact=text_exact,
                stopped=stopped,
                strict=bool(stopped and parsed and exact and text_exact and len(codes) == len(gold) + 1),
                length=len(codes),
            )
        )
        if prompts is not None:
            from .counts_errors import diagnose

            rows[-1]["lines"] = diagnose(prompts[len(rows) - 1], expected, actual)
    return rows
