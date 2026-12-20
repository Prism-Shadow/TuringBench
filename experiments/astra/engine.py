"""Offline, bounded batched decoding. Intentionally separate from grading and splits."""

import gc
import time

from core import load, require, uid, weights

SMALL = "Qwen2.5-1.5B-Instruct"
MEDIUM = "Qwen3-4B-Instruct-2507"


def prepare(model_name):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available(), "CUDA required for batch generation")
    path = weights(model_name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    tok.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    meta = load(path / "meta.json")
    print(
        "loaded",
        model_name,
        meta["sha"],
        transformers.__version__,
        torch.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    return (
        model,
        tok,
        dict(
            model=model_name,
            revision=meta["sha"],
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype="bfloat16",
            attention="sdpa",
        ),
    )


def prepare_chat(tok, messages):
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def decode(engine, items, max_tokens, sampling=None):
    import torch

    model, tok, meta = engine
    prompts = [prepare_chat(tok, item["messages"]) for item in items]
    tensors = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    seed = int(uid("batch", *(item["id"] for item in items))[:8], 16)
    torch.manual_seed(seed)
    batch_ids = [item["id"] for item in items]
    stop = model.generation_config.eos_token_id
    stops = {stop} if isinstance(stop, int) else set(stop)
    elapsed = time.perf_counter()
    with torch.inference_mode():
        gen = model.generate(
            **tensors,
            do_sample=bool(sampling),
            max_new_tokens=max_tokens,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            **(sampling or dict(top_p=1.0, top_k=50, temperature=1.0)),
        )
    output = gen[:, tensors.input_ids.shape[1] :].tolist()
    elapsed = time.perf_counter() - elapsed
    results = []
    for ids, mask in zip(output, tensors.attention_mask.sum(1).tolist()):
        n = next((k for k, num in enumerate(ids, 1) if num in stops), len(ids))
        s = tok.decode(ids[:n], skip_special_tokens=True).strip()
        results.append(
            (
                s,
                dict(
                    **meta,
                    max_tokens=max_tokens,
                    sampling=sampling or {},
                    batch=batch_ids,
                    seed=seed,
                    input_tokens=mask,
                    output_tokens=n,
                    stopped=ids[n - 1] in stops,
                    batch_seconds=round(elapsed, 3),
                ),
            )
        )
    return results


def safe_decode(engine, items, max_tokens, sampling=None):
    import torch

    try:
        return decode(engine, items, max_tokens, sampling)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    m = len(items) // 2
    print("Reducing batch size", len(items), "->", m, flush=True)
    return safe_decode(engine, items[:m], max_tokens, sampling) + safe_decode(
        engine, items[m:], max_tokens, sampling
    )


def batches(jobs, budget, cap):
    pending = []
    longest = 0
    for item in jobs:
        n = item["estimate"]
        if pending and (max(longest, n) * (len(pending) + 1) > budget or len(pending) >= cap):
            yield pending
            pending = []
            longest = 0
        longest = max(longest, n)
        pending.append(item)
    if pending:
        yield pending
