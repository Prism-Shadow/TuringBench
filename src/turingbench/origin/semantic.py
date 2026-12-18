"""Frozen multilingual sentence embeddings for outcome evaluation only (never training features)."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, rng, uid, write


def encode(texts, device="cpu", threads=6):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    base = Path(os.getenv("TB_MODELS", "models")) / "LaBSE"
    pool = json.loads((base / "1_Pooling/config.json").read_text())
    if not pool["pooling_mode_cls_token"] or pool["pooling_mode_mean_tokens"]:
        raise RuntimeError("Unexpected sentence pooling")
    max_len = int(json.loads((base / "sentence_bert_config.json").read_text())["max_seq_length"])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = (
        AutoModel.from_pretrained(base, local_files_only=True, attn_implementation="sdpa").eval().to(device)
    )
    linear = load_file(base / "2_Dense/model.safetensors", device=device)
    vectors, report = {}, Counter()
    start = time.perf_counter()
    items = []
    width = max_len - tokenizer.num_special_tokens_to_add(pair=False)
    # Split into non-overlapping wordpiece chunks; never silently truncate a long document.
    for key, txt in texts.items():
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > width:
            report["segmented"] += 1
        for start_ix in range(0, max(1, len(ids)), width):
            section = ids[start_ix : start_ix + width]
            items.append(
                (key, [tokenizer.cls_token_id, *section, tokenizer.sep_token_id], max(1, len(section)))
            )
    items.sort(key=lambda item: (len(item[1]), item[0]))
    with torch.inference_mode():
        for i in range(0, len(items), 32):
            batch = items[i : i + 32]
            batch_width = max(len(b[1]) for b in batch)
            ids = torch.full((len(batch), batch_width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for index, (_, tokens, _) in enumerate(batch):
                ids[index, : len(tokens)] = torch.tensor(tokens)
                mask[index, : len(tokens)] = 1
            x = model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state[:, 0]
            x = torch.tanh(torch.nn.functional.linear(x, linear["linear.weight"], linear["linear.bias"]))
            x = torch.nn.functional.normalize(x, p=2, dim=1).cpu().numpy()
            for (key, _, weight), v in zip(batch, x):
                vectors[key] = vectors.get(key, 0) + weight * v
            if i % 1024 == 0:
                print(i, len(items), round(time.perf_counter() - start, 1), flush=True)
    print("semantic", len(vectors), report)
    return {k: v / max(np.linalg.norm(v), 1e-10) for k, v in vectors.items()}


def choices(rows, idx, n=15):
    """Each query gets the same distractors on both sides. Use at most one per unrelated group."""
    r = rows[idx]
    random = rng("distractors", r["case"])
    old = {r["group"]}
    result = []
    for j in random.sample(range(len(rows)), len(rows)):
        key = rows[j]["group"]
        if key not in old:
            old.add(key)
            result.append(j)
            if len(result) == n:
                break
    return result


def keys(r, variants=("phi", "q4-qa")):
    yield "context", r["context"]
    yield "human", r["human"]
    yield "ai", r["ai"]
    for k, text in r.get("variants", {}).items():
        if k in variants:
            yield k, text


def assess(rows, vectors, variants=("phi", "q4-qa")):
    seq = defaultdict(dict)
    for i, r in enumerate(rows):
        for k, value in keys(r, variants):
            seq[k][i] = vectors[uid(value)]
    for i, r in enumerate(rows):
        neighbors = choices(rows, i)
        base = seq["context"][i]
        result = {}
        for k, bank in seq.items():
            if k == "context" or i not in bank:
                continue
            v = bank[i]
            score = float(v @ base)
            metrics = dict(affinity=score)
            if len(neighbors) == 15:
                alt = np.stack([seq["context"][j] for j in neighbors]) @ v
                metrics["retrieval"] = float(score > alt.max())
                metrics["specificity"] = float(score - alt.mean())
                if all(j in bank for j in neighbors):
                    metrics["answer_sim"] = float((np.stack([bank[j] for j in neighbors]) @ v).mean())
            result[k] = {name: round(val, 7) for name, val in metrics.items()}
        yield dict(case=r["case"], results=result)


def main(name, device, threads):
    sets = defaultdict(list)
    texts = {}
    for r in read(f"work/{name}.jsonl.gz"):
        if r["split"] not in {"test", "external"}:
            continue
        sets[(r["domain"], r["lang"], r["split"])].append(r)
        for _, t in keys(r):
            texts[uid(t)] = t
    print("sets", [(s, len(g)) for s, g in sets.items()])
    vectors = encode(texts, device, threads)
    result = (x for group in sets.values() for x in assess(group, vectors))
    write(f"work/{name}-semantic.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["text", "abstracts", "qa"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", default=6, type=int)
    a = p.parse_args()
    main(a.name, a.device, a.threads)
