"""Evaluate separate menus under a shared causal history without repeating its tokens.

For a single situation the original messages differ only in their menu suffixes.
Independent position IDs and a full 4D SDPA mask give each suffix exactly the
same visible history as running its complete sequence on its own.
"""

from __future__ import annotations

import numpy as np

from .agent_policy import format_choice

VERSION = "grid-prefix-v1"
LIMIT = 4096
BATCH = 4


def split(seqs):
    if len(seqs) < 2 or not all(1 < len(s) <= LIMIT for s in seqs):
        raise ValueError("Invalid prompt set")
    n = 0
    for tokens in zip(*seqs):
        if len(set(tokens)) != 1:
            break
        n += 1
    if not 0 < n < min(map(len, seqs)):
        raise ValueError("Need a proper common prefix and distinct suffixes")
    return seqs[0][:n], [s[n:] for s in seqs]


def layout(batch, pad):
    branches = len(batch[0][1])
    if branches < 2 or any(len(ends) != branches for _, ends in batch):
        raise ValueError("Different numbers of menu layouts")
    left = max(len(head) for head, _ in batch)
    step = max(len(end) for _, ends in batch for end in ends)
    left += -(left + branches * step) % 8
    width = left + branches * step
    if width > LIMIT:
        raise ValueError("Oversized combined context")
    ids = np.full((len(batch), width), pad, dtype=np.int64)
    position = np.zeros_like(ids)
    segment = np.full_like(ids, -1)
    for j, (prefix, suffixes) in enumerate(batch):
        off = left - len(prefix)
        ids[j, off:left] = prefix
        position[j, off:left] = np.arange(len(prefix))
        segment[j, off:left] = 0
        for i, suffix in enumerate(suffixes, 1):
            stop = left + i * step
            a = stop - len(suffix)
            ids[j, a:stop] = suffix
            position[j, a:stop] = len(prefix) + np.arange(len(suffix))
            segment[j, a:stop] = i
    return ids, position, segment, np.arange(left + step - 1, width, step, dtype=np.int64)


def mask_for(segment):
    """The SDPA boolean mask is True for visible key positions. Padding may only see itself."""

    key = segment[:, None, :]
    query = segment[:, :, None]
    visible = ((key == 0) | ((query == key) & (key > 0))) & (query >= 0)
    visible.tril_()
    visible.diagonal(dim1=-2, dim2=-1).fill_(True)
    return visible[:, None, :, :]


def logits(model, items, pad, device):
    import torch

    ids, pos, seg, keep = (torch.as_tensor(x, device=device) for x in layout(items, pad))
    mask = mask_for(seg)
    z = model(
        input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=False, logits_to_keep=keep
    ).logits
    if z.shape[:2] != (len(items), keep.shape[0]):
        raise ValueError("Wrong count of suffix positions")
    return z


def encode(tok, row, options):
    sequences = []
    for variant in options:
        text = format_choice(row["text"], row["options"], variant)
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, return_dict=True
        )["input_ids"]
        sequences.append(ids)
    return split(sequences)


def score(policy, rows, options):
    import torch

    if policy.model.config._attn_implementation != "sdpa" or policy.name not in ("q4", "phi"):
        raise ValueError("Unexpected grid model or attention implementation")
    groups = [encode(policy.tok, r, order) for r, order in zip(rows, options, strict=True)]
    result = []
    with torch.inference_mode():
        for i in range(0, len(groups), BATCH):
            z = logits(policy.model, groups[i : i + BATCH], policy.tok.pad_token_id, "cuda").float()
            s = z[:, :, policy.letters] - z.logsumexp(-1, keepdim=True)
            result.extend(s.cpu().numpy().astype(float))
            del s, z
    torch.cuda.empty_cache()
    if len(result) != len(rows) or not np.isfinite(result).all():
        raise ValueError("Invalid grid scores")
    return result
