"""Fit native Qwen3 reasoning-mode LoRA. Development chooses the checkpoint. Test is never read."""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time

import numpy as np
import torch
from core import (
    BASE,
    BASE_REV,
    SEED,
    WORK,
    append,
    dump,
    hash_file,
    load,
    read,
    require,
    save,
    uid,
    weights,
)
from model import (
    ADAPTER,
    MODEL_ROOT,
    batching,
    encode_train,
    free_decode,
    make_trainable,
    predict,
    seed_all,
    train_loss,
    verify_decoding,
)
from sklearn.metrics import roc_auc_score
from supervision import REFERENCES, SFT, TEXT_LABELS, token_check, view_path


def grouped(batches, target):
    block = []
    n = 0
    for batch in batches:
        block.append(batch)
        n += len(batch)
        if n >= target:
            yield block
            block = []
            n = 0
    if block:
        yield block


def validation(model, tok, rows, canary):
    model.eval()
    scores = predict(model, tok, rows)
    parts = {}
    for view in ("full", "matched"):
        focus = [r for r in rows if r["view"] == view]
        y = np.array([r["y"] for r in focus])
        x = np.array([scores[r["id"]]["margin"] for r in focus])
        weights = np.array([r["source_weight"] for r in focus])
        loss = np.average(np.logaddexp(0, x) - y * x, weights=weights)
        parts[view] = dict(
            auc=float(roc_auc_score(y, x, sample_weight=weights)),
            loss=float(loss),
            balanced_accuracy=float(np.average((x > 0) == y, weights=weights)),
        )
    outputs = free_decode(model, tok, canary)
    checks = [verify_decoding(row, outputs[row["id"]]) for row in canary]
    rates = {
        k: round(sum(bool(x[k]) for x in checks) / len(checks), 6)
        for k in ("closed", "parseable", "faithful", "verified")
    }
    # Predeclared development-only selection combines discrimination, calibration quality and auditability.
    quality = (
        sum(0.5 * (parts[v]["auc"] - 0.07 * min(parts[v]["loss"], 3.0)) for v in parts)
        + 0.07 * rates["verified"]
    )
    return dict(metrics=parts, canary=len(canary), free_generation=rates, criterion=float(quality))


def schedule(step, total, peak):
    warmup = max(3, round(0.06 * total))
    if step <= warmup:
        return peak * step / warmup
    ratio = (step - warmup) / (total - warmup)
    return peak * (0.10 + 0.90 * (1 + math.cos(math.pi * ratio)) * 0.5)


def fit(opts):
    import peft
    import transformers

    require(not ADAPTER.exists(), "The adapter already exists. Choose a fresh output directory.")
    seed_all()
    manifest = load(SFT / "manifest.json")
    require(manifest["thinking"] and manifest["reference_sha256"] == hash_file(REFERENCES), "manifest drift")
    train = []
    dev = []
    for split, target in (("train", train), ("dev", dev)):
        for view in ("full", "matched"):
            path = view_path(split, view)
            require(hash_file(path) == manifest["by_split"][f"{view}-{split}"]["sha256"], "Data changed")
            target.extend(read(path))
    require(len({r["id"] for r in train}) == len(train), "duplicate training key")
    require(not {x["group"] for x in train} & {x["group"] for x in dev}, "group drift")
    require(all(row["split"] == "dev" for row in dev), "invalid dev")
    model, tok = make_trainable(opts.rank, not opts.no_checkpointing)
    label_ids = [token_check(tok)[s] for s in TEXT_LABELS]
    data = encode_train(train, tok)
    canary = sorted(dev, key=lambda r: uid("canary", r["id"]))[:32]
    plans = [
        list(grouped(batching(data, opts.budget, opts.cap, SEED + i), opts.accum)) for i in range(opts.epochs)
    ]
    steps = sum(map(len, plans))
    p = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(q.numel() for q in p)
    total = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(p, lr=opts.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True)
    config = dict(
        base=BASE,
        revision=BASE_REV,
        seed=SEED,
        trainable=trainable,
        parameters=total,
        views=["full", "matched"],
        enable_thinking=True,
        native_chat_template=True,
        recipe=vars(opts),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        peft=peft.__version__,
        python=sys.version.split()[0],
        sft_sha256=hash_file(SFT / "manifest.json"),
        train_rows=len(train),
        dev_rows=len(dev),
        target_ids=label_ids,
        total_steps=steps,
        base_weights_sha256=hash_file(weights(BASE) / "model.safetensors"),
        training_tokens_per_epoch=sum(len(x["inputs"]) + 1 for x in data),
        objective="CE(analysis) + 0.55 CE(binary) + 0.17 CE(label) + 0.05 CE(end)",
        selection="mean across views of (dev AUC - 0.07*min(log loss,3)) + 0.07*verified rate on fixed dev subsample",
        dtype="bfloat16",
        trained_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    run = WORK / ("smoke" if opts.smoke else "checkpoints")
    run.mkdir(exist_ok=True, parents=True)
    save(run / "train_config.json", config)
    print("config", dump(config), flush=True)
    tracker = run / "last.pt"
    history = []
    start = 0
    step = 0
    processed = 0
    begin_seconds = 0.0
    if tracker.exists() and not opts.smoke:
        # This file is produced only in this local run. Verify data and recipe prior to restore.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = torch.load(tracker, weights_only=True, map_location="cpu")
        require(state["configuration"] == dump(config), "Changed resume configuration")
        history = state["history"]
        start = state["epoch"]
        load_path = run / f"epoch-{start}" / "adapter_model.safetensors"
        require(state["checkpoint_hash"] == hash_file(load_path), "Changed checkpoint")
        set_peft_model_state_dict(model, load_file(load_path))
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        processed = state["processed"]
        begin_seconds = state["elapsed"]
        print("resumed after epoch", start, flush=True)
    timer_start = time.monotonic()
    last = timer_start
    for i in range(start, opts.epochs):
        epoch = i + 1
        model.train()
        aggregate = torch.zeros(5, device=model.device)
        tokens = 0
        for block in plans[i]:
            step += 1
            lr = schedule(step, steps, opts.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            denominator = sum(x["weight"] for b in block for x in b)
            opt.zero_grad(set_to_none=True)
            for batch in block:
                loss, stats = train_loss(model, tok, batch, label_ids)
                (loss / denominator).backward()
                aggregate += stats
                n = sum(r["length"] for r in batch)
                tokens += n
                processed += n
            norm = torch.nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=True)
            opt.step()
            if torch.cuda.memory_reserved() > 5600 * 1024**2:
                torch.cuda.empty_cache()
            if (
                step <= 3
                or step % 20 == 0
                or time.monotonic() - last > 85
                or (start and step <= history[start - 1]["step"] + 2)
            ):
                last = time.monotonic()
                v = aggregate.cpu().tolist()
                report = dict(
                    epoch=epoch,
                    step=step,
                    of=steps,
                    lr=round(lr, 9),
                    analysis=round(v[0] / v[4], 5),
                    binary=round(v[1] / v[4], 5),
                    label=round(v[2] / v[4], 5),
                    acc=round(v[3] / v[4], 5),
                    grad_norm=round(float(norm), 4),
                    tokens=processed,
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                    reserved_mib=round(torch.cuda.memory_reserved() / 2**20),
                    elapsed=round(begin_seconds + last - timer_start),
                    tps=round(processed / max(0.001, begin_seconds + last - timer_start), 1),
                )
                print("update", dump(report), flush=True)
                append(run / "steps.jsonl", report)
            if opts.smoke and step >= opts.smoke:
                print("smoke forward/backward passed", flush=True)
                return
        path = run / f"epoch-{epoch}"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        torch.cuda.empty_cache()
        result = validation(model, tok, dev, canary)
        result.update(
            epoch=epoch,
            step=step,
            tokens=tokens,
            seconds=round(begin_seconds + time.monotonic() - timer_start),
            weights_sha256=hash_file(path / "adapter_model.safetensors"),
        )
        history.append(result)
        save(run / "epochs.json", history)
        print("development", dump(result), flush=True)
        state = dict(
            configuration=dump(config),
            history=history,
            epoch=epoch,
            processed=processed,
            step=step,
            optimizer=opt.state_dict(),
            elapsed=begin_seconds + time.monotonic() - timer_start,
            checkpoint_hash=result["weights_sha256"],
        )
        torch.save(state, run / "last.partial")
        (run / "last.partial").replace(tracker)
    best = max(history, key=lambda h: (h["criterion"], -h["epoch"]))
    from_dir = run / f"epoch-{best['epoch']}"
    ADAPTER.mkdir(exist_ok=False, parents=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(from_dir / fname, ADAPTER / fname)
    # Avoid recording absolute local paths in a portable adapter.
    adapter_cfg = load(ADAPTER / "adapter_config.json")
    adapter_cfg["base_model_name_or_path"] = "Qwen/" + BASE
    save(ADAPTER / "adapter_config.json", adapter_cfg)
    require(hash_file(ADAPTER / "adapter_model.safetensors") == best["weights_sha256"], "corrupt copy")
    save(
        MODEL_ROOT / "training.json",
        dict(
            **config,
            history=history,
            selected=best,
            trained_sequences=len(data) * len(plans),
            tokens_processed=processed,
            elapsed=round(begin_seconds + time.monotonic() - timer_start),
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        ),
    )
    print("selected", dump(best), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.000105)
    p.add_argument("--accum", type=int, default=16, help="approximate sequences per optimizer step")
    p.add_argument("--cap", type=int, default=6)
    p.add_argument("--budget", type=int, default=3800)
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--smoke", type=int, default=0, help="run only N updates without saving a model")
    fit(p.parse_args())
