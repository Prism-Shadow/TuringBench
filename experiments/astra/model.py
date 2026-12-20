"""Qwen3-0.6B LoRA. Public output is a verifiable analysis followed by one of two labels."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from core import BASE, OUT, SEED, load, require, weights
from supervision import TEXT_LABELS, encode, token_check, tokenizer
from torch.nn import functional as F

MODEL_ROOT = OUT / "model"
ADAPTER = MODEL_ROOT / "adapter"
CALIBRATION = MODEL_ROOT / "calibration.json"


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        # Avoid WDDM shared-memory paging on variable-length batches. This is process-local.
        torch.cuda.set_per_process_memory_fraction(0.68)


def base(device="cuda"):
    from transformers import AutoModelForCausalLM

    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA backend unavailable")
    tok = tokenizer()
    token_check(tok)
    model = AutoModelForCausalLM.from_pretrained(
        weights(BASE),
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    return model, tok


def open_adapter(path=ADAPTER, device="cuda"):
    from peft import PeftModel

    model, tok = base(device=device)
    cfg = load(Path(path) / "adapter_config.json")
    require(cfg["task_type"] == "CAUSAL_LM", "Unexpected adapter")
    local = PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True)
    local.config.use_cache = True
    local.eval()
    return local, tok


def make_trainable(rank, checkpointing):
    from peft import LoraConfig, TaskType, get_peft_model

    model, tok = base()
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, config)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    return model, tok


def batching(examples, budget=4000, cap=6, seed=None):
    # For evaluation we do not shuffle order within an equal length bucket.
    samples = sorted(examples, key=lambda x: x["length"])
    if seed is not None:
        rng = random.Random(seed)
        for i in range(0, len(samples), 36):
            subset = samples[i : i + 36]
            rng.shuffle(subset)
            samples[i : i + 36] = subset
    batches = []
    group = []
    peak = 0
    for r in samples:
        n = r["length"]
        if group and (max(peak, n) * (len(group) + 1) > budget or len(group) >= cap):
            batches.append(group)
            group = []
            peak = 0
        group.append(r)
        peak = max(peak, n)
    if group:
        batches.append(group)
    if seed is not None:
        rng.shuffle(batches)
    return batches


def dense(rows, pad, device):
    n = max(map(len, rows))
    ids = torch.tensor([[pad] * (n - len(x)) + x for x in rows], device=device, dtype=torch.long)
    lengths = torch.tensor([len(x) for x in rows], device=device, dtype=torch.long)
    attention = (torch.arange(n, device=device)[None, :] >= (n - lengths)[:, None]).long()
    positions = (attention.cumsum(-1) - 1).clamp(min=0)
    return ids, attention, positions


def encode_train(rows, tok):
    sequences = tok(
        [r["prompt"] for r in rows], add_special_tokens=False, return_attention_mask=False
    ).input_ids
    target = tok(
        [r["supervised_analysis"] + r["answer"] + "<|im_end|>" for r in rows],
        add_special_tokens=False,
        return_attention_mask=False,
    ).input_ids
    ids = token_check(tok)
    out = []
    for r, a, b in zip(rows, sequences, target):
        require(r["split"] == "train" and r["model"] != "Qwen3-4B-Instruct-2507", "training leak")
        require(
            b[0] == ids["<think>"] and b[-2:] == [ids[TEXT_LABELS[r["y"]]], ids["<|im_end|>"]],
            "Unexpected supervised target",
        )
        out.append(
            dict(
                id=r["id"],
                length=len(a) + len(b) - 1,
                inputs=a + b[:-1],
                labels=b,
                y=r["y"],
                weight=r["source_weight"],
            )
        )
    return out


def train_loss(model, tok, rows, label_ids):
    ids, masks, positions = dense([r["inputs"] for r in rows], tok.pad_token_id, model.device)
    labels, active, _ = dense([r["labels"] for r in rows], -100, model.device)
    logits = model(
        input_ids=ids,
        attention_mask=masks,
        position_ids=positions,
        use_cache=False,
        logits_to_keep=labels.shape[-1],
    ).logits.float()
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    generation = ce[:, :-2].sum(1) / active[:, :-2].sum(1)
    label = ce[:, -2]
    stop = ce[:, -1]
    binary_logits = logits[:, -2, label_ids]
    y = torch.tensor([r["y"] for r in rows], device=model.device)
    binary = F.cross_entropy(binary_logits, y, reduction="none")
    weights = torch.tensor([r["weight"] for r in rows], device=model.device)
    # Explicitly train native analysis tokens, class contrast and termination.
    obj = generation + 0.55 * binary + 0.17 * label + 0.05 * stop
    info = torch.stack(
        (
            (weights * generation).sum(),
            (weights * binary).sum(),
            (weights * label).sum(),
            (weights * ((binary_logits.argmax(1)) == y)).sum(),
            weights.sum(),
        )
    ).detach()
    return (obj * weights).sum(), info


def prompt_inputs(rows, tok, kind):
    if kind == "evidence":
        texts = [r["prompt"] + r["supervised_analysis"] for r in rows]
    elif kind == "cues_only":
        texts = [
            r["prompt"].split("〈材料〉\n", 1)[0]
            + "〈材料〉\n[正文被遮盖]\n〈结束〉\n观察指标 |"
            + r["prompt"].split("〈结束〉\n观察指标 |", 1)[1]
            + r["supervised_analysis"]
            for r in rows
        ]
    elif kind == "plain":
        # Robustness probe. No statistical cues or analysis in the sequence.
        texts = [
            r["prompt"].split("〈结束〉\n观察指标 |", 1)[0]
            + "〈结束〉\n请直接判断。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            for r in rows
        ]
    elif kind == "decode":
        texts = [r["prompt"] for r in rows]
    else:
        raise ValueError(kind)
    tokens = tok(texts, add_special_tokens=False, return_attention_mask=False).input_ids
    return [dict(id=r["id"], inputs=t, length=len(t)) for r, t in zip(rows, tokens)]


@torch.inference_mode()
def predict(model, tok, rows, budget=10240, kind="evidence"):
    """Contrast the logits immediately following a label-free, text-derived analysis."""
    model.eval()
    label_ids = [encode(tok, t)[0] for t in TEXT_LABELS]
    jobs = prompt_inputs(rows, tok, kind)
    scores = {}
    for batch in batching(jobs, budget, 12):
        ids, masks, positions = dense([r["inputs"] for r in batch], tok.pad_token_id, model.device)
        logits = (
            model(
                input_ids=ids, attention_mask=masks, position_ids=positions, use_cache=False, logits_to_keep=1
            )
            .logits[:, -1, :]
            .float()
        )
        pair = logits[:, label_ids]
        mass = (torch.logsumexp(pair, -1) - torch.logsumexp(logits, -1)).exp().cpu().tolist()
        for item, margin, prob in zip(batch, (pair[:, 1] - pair[:, 0]).cpu().tolist(), mass):
            scores[item["id"]] = dict(margin=margin, class_mass=prob)
    return scores


@torch.inference_mode()
def free_decode(model, tok, rows, budget=11200, max_new=168):
    """Greedy, unconstrained native-mode generation. No prefilled analysis or label."""
    model.eval()
    jobs = prompt_inputs(rows, tok, "decode")
    results = {}
    for batch in batching(jobs, budget, 15):
        ids, masks, _ = dense([r["inputs"] for r in batch], tok.pad_token_id, model.device)
        gen = model.generate(
            input_ids=ids,
            attention_mask=masks,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            max_new_tokens=max_new,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        for item, sequence in zip(batch, gen[:, ids.shape[1] :].cpu().tolist()):
            stop = tok.eos_token_id in sequence
            if stop:
                sequence = sequence[: sequence.index(tok.eos_token_id)]
            s = tok.decode(sequence, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            results[item["id"]] = dict(text=s, stopped=stop, tokens=len(sequence))
    return results


def verify_decoding(sample, output):
    s = output["text"]
    head, sep, rest = s.partition("</think>")
    structure = bool(
        sep
        and s.startswith("<think>\n")
        and s.count("<think>") == 1
        and s.count("</think>") == 1
        and head[7:].strip()
    )
    analysis = head + sep + "\n\n"
    answer = rest.strip()
    exact = structure and analysis == sample["supervised_analysis"]
    legal = bool(structure and answer in TEXT_LABELS and output["stopped"])
    return dict(
        closed=structure,
        faithful=exact,
        parseable=legal,
        verified=bool(exact and legal),
        label=answer if legal else None,
        generated_tokens=output["tokens"],
    )
