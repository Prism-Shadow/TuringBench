"""Causal LoRA SFT on cross-fitted evidence IDs followed by the observed source label."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .catalog import ARTIFACTS, DATA, DOMAINS, load_json, matrix, save_json, sha256
from .common import SEED, read, rng, uid
from .decoder import ADAPTER, Codec, decode, load_base
from .evidence import BASE, BASE_REVISION, VERSION, table, target


def prepare(codec, domains, cap, dev_cap):
    """Cut by case, not by side. Neither calibration nor test rows supply any training examples."""
    train, development, stats = [], {}, {}
    for d in domains:
        file = DATA / "supervision" / f"{d}.jsonl.gz"
        tasks = sorted(read(file), key=lambda r: uid("subsample", r["case"]))
        if cap:
            tasks = tasks[:cap]
        prompts = [v for r in tasks for v in r["inputs"]]
        labels = [v for r in tasks for v in r["targets"]]
        codes = codec.encode(d, prompts)
        for p, seq, a in zip(prompts, codes, labels, strict=True):
            if target(p) != a[:4]:
                raise ValueError("Invalid supervised evidence sequence")
            train.append((seq, codec.answer(a)))
        refs = load_json(ARTIFACTS / "reference" / f"{d}.json")
        if refs["sha256"] != codec.schemas[d]["sha256"]:
            raise ValueError("Stale reference")
        dev_cases = sorted(matrix(d, ["dev"]), key=lambda r: uid("select-dev", r["case"]))[:dev_cap]
        problems = [table(refs["reference"], x) for q in dev_cases for x in q["x"]]
        enc = codec.encode(d, problems)
        development[d] = [(t, e, target(t), i % 2) for i, (t, e) in enumerate(zip(problems, enc))]
        stats[d] = dict(train_pairs=len(tasks), dev_pairs=len(dev_cases), supervision_sha256=sha256(file))
    return train, development, stats


def curriculum(samples, epoch, batch_size):
    """Randomize each epoch, with small buckets to reduce padding."""
    random = rng("sft", epoch)
    order = list(range(len(samples)))
    random.shuffle(order)
    batches = []
    block = 24 * batch_size
    for start in range(0, len(order), block):
        group = sorted(order[start : start + block], key=lambda i: len(samples[i][0]))
        batches.extend(group[i : i + batch_size] for i in range(0, len(group), batch_size))
    random.shuffle(batches)
    return batches


def language_loss(model, samples, codec, device):
    import torch
    import torch.nn.functional as F

    inputs, mask = codec.pad_left([x + y for x, y in samples], device)
    labels = torch.tensor([y + [codec.eos] for _, y in samples], dtype=torch.long, device=device)
    logits = model(
        input_ids=inputs,
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
        use_cache=False,
        logits_to_keep=labels.shape[1],
    ).logits
    # Only response positions reach the vocabulary projection. No next-token loss on the prompt.
    per_token = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
    weights = per_token.new_tensor(codec.weights)
    denominator = per_token.new_tensor(getattr(codec, "normalizer", codec.weights)).sum()
    return (per_token * weights).sum(-1).mean() / denominator


def quality(model, codec, development, device, batch_size):
    from sklearn.metrics import roc_auc_score

    model.eval()
    records = defaultdict(list)
    all_cases = [(d, *item) for d, tasks in development.items() for item in tasks]
    all_cases.sort(key=lambda r: len(r[2]))
    for start in range(0, len(all_cases), batch_size):
        batch = all_cases[start : start + batch_size]
        out = decode(model, codec, [r[1] for r in batch], [r[2] for r in batch], device)
        for (d, _, _, truth, y), result in zip(batch, out):
            desired = codec.selected(truth)
            got = codec.selected(result["codes"])
            recall = len(desired & got) / len(desired) if desired else 1
            records[d].append([y, result["margin"], result["codes"] == truth, recall, result["valid"] / 5])
    data = {}
    for d, values in records.items():
        y, z, exact, recall, valid = np.asarray(values).T
        data[d] = dict(
            auc=float(roc_auc_score(y, z)),
            n=len(y),
            evidence_exact=float(exact.mean()),
            evidence_recall=float(recall.mean()),
            grammar=float(valid.mean()),
            log_loss=float(np.logaddexp(0, z * (1 - 2 * y)).mean()),
        )
    macro = {k: float(np.mean([r[k] for r in data.values()])) for k in data[next(iter(data))] if k != "n"}
    # Lock the tradeoff before touching calibration or test observations.
    utility = macro["auc"] + 0.10 * macro["evidence_recall"] + 0.025 * macro["evidence_exact"]
    return dict(utility=utility, macro=macro, domains=data)


def persist(model, dest):
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    file = dest / "adapter_config.json"
    cfg = load_json(file)
    cfg.update(base_model_name_or_path=BASE, revision=BASE_REVISION)
    if isinstance(cfg["target_modules"], list):
        cfg["target_modules"].sort()
    save_json(file, cfg)


def publish(run_dir, direct=False, *, windows=False):
    """Copy the selected LoRA delta only. Optimizer and base weights stay local."""
    manifest = load_json(run_dir / "history.json")
    expected, dest, history, ver = DOMAINS, ADAPTER, ARTIFACTS / "training.json", VERSION
    if windows:
        from . import passage_train, passages
        from .writing import TEXT_DOMAINS

        expected, dest, history, ver = (TEXT_DOMAINS, passages.MODEL, passage_train.HISTORY, passages.VERSION)
        if (
            direct
            or manifest["settings"]["cap"] != passage_train.CAP
            or manifest["settings"]["dev_cap"] != passage_train.DEV
            or manifest["settings"]["epochs"] != 2
        ):
            raise ValueError("Unexpected passage reader settings")
    elif direct:
        from . import segments
        from .writing import TEXT_DOMAINS

        expected, dest, history, ver = (
            TEXT_DOMAINS,
            segments.ADAPTER,
            ARTIFACTS / "training-direct.json",
            segments.VERSION,
        )
    if set(manifest["data"]) != set(expected) or not manifest["complete"] or manifest["version"] != ver:
        raise ValueError("Refusing to publish an incomplete experimental run")
    selected = run_dir / manifest["best"]
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(selected / file, dest / file)
    manifest["adapter_sha256"] = sha256(dest / "adapter_model.safetensors")
    save_json(history, manifest)


def train(args, *, seed=SEED, constant=False):
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(args.threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.publish and (seed != SEED or constant):
        raise ValueError("Training contrast must remain separate from the application")
    transformers.set_seed(seed)
    args.output.mkdir(parents=True, exist_ok=True)
    device = args.device
    gpu = device.startswith("cuda")
    base, tok = load_base(args.base, device)
    evaluate = quality
    loss_function = language_loss
    chinese = getattr(args, "counts", False)
    windows = getattr(args, "passages", False)
    if chinese:
        from . import counts, counts_train
        from .counts_tokens import Chinese

        if windows or constant or args.direct or args.domains:
            raise ValueError("Unexpected mixed experiment")
        codec = Chinese(tok)
        samples, dev, stats = counts_train.prepare(codec)
        version = counts.VERSION
        loss_function = counts_train.language_loss
        evaluate = counts_train.quality
    elif windows:
        from . import passage_train, passages
        from .writing import TEXT_DOMAINS

        codec = passages.PassageReader(tok)
        samples, dev, stats = passage_train.prepare(
            codec, args.domains or sorted(TEXT_DOMAINS), args.cap, args.dev_cap
        )
        version = passages.VERSION
        evaluate = passage_train.quality
    elif args.direct:
        from . import segments
        from .direct import PassageCodec, prepare_direct
        from .writing import TEXT_DOMAINS

        codec = PassageCodec(tok)
        samples, dev, stats = prepare_direct(
            codec, args.domains or sorted(TEXT_DOMAINS), args.cap, args.dev_cap
        )
        version = segments.VERSION
    else:
        codec = Codec(tok)
        samples, dev, stats = prepare(codec, args.domains or DOMAINS, args.cap, args.dev_cap)
        version = VERSION
    if constant:
        if windows:
            raise ValueError("The passage reader has no prefix to neutralize")
        from .supervision import constant_quality, mask

        samples = mask(codec, samples)
        evaluate = constant_quality
        version += "-constant"
    lengths = [len(x) + len(y) for x, y in samples]
    print("training sequences", len(samples), "tokens", sum(lengths), "longest", max(lengths), flush=True)
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.03,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, config)
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pars = [p for p in model.parameters() if p.requires_grad]
    model.print_trainable_parameters()
    info = dict(
        data=stats,
        version=version,
        base=BASE,
        revision=BASE_REVISION,
        seed=seed,
        trainable=sum(p.numel() for p in pars),
        length_sum=sum(lengths),
        software=dict(
            torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__
        ),
        settings={k: v for k, v in vars(args).items() if k not in {"output", "base", "domains", "publish"}},
        device=torch.cuda.get_device_name() if gpu else "cpu",
        epochs={},
        complete=False,
    )
    if not args.skip_zero:
        baseline = evaluate(model, codec, dev, device, 2 * args.batch)
        info["untrained"] = baseline
        print("base", baseline["macro"], flush=True)
    save_json(args.output / "history.json", info)
    optimizer = torch.optim.AdamW(pars, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=gpu)
    n_batches = math.ceil(len(samples) / args.batch)
    steps = math.ceil(n_batches / args.accumulate) * args.epochs
    warmup = max(1, round(0.045 * steps))
    step = 0
    start = time.perf_counter()
    best = -math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = curriculum(samples, epoch, args.batch)
        losses = []
        avg = []
        for i in range(0, len(batches), args.accumulate):
            section = batches[i : i + args.accumulate]
            tot = sum(map(len, section))
            step += 1
            pct = max(0, step - warmup) / max(1, steps - warmup)
            factor = step / warmup if step <= warmup else 0.1 + 0.9 * (1 + math.cos(math.pi * pct)) / 2
            optimizer.param_groups[0]["lr"] = args.lr * factor
            optimizer.zero_grad(set_to_none=True)
            for ids in section:
                loss = loss_function(model, [samples[j] for j in ids], codec, device)
                (loss * (len(ids) / tot)).backward()
                avg.append(loss.detach().float())
            torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 25 == 0 or step == 1 or i + len(section) == len(batches):
                mean = float(torch.stack(avg).mean())
                avg = []
                losses.append([step, round(mean, 6)])
                print(
                    "step",
                    step,
                    steps,
                    "loss",
                    round(mean, 4),
                    "elapsed",
                    round(time.perf_counter() - start, 1),
                    "peak_GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2) if gpu else 0,
                    flush=True,
                )
        snapshot = "epoch-" + str(epoch)
        persist(model, args.output / snapshot)
        if gpu:
            torch.cuda.empty_cache()
        result = evaluate(model, codec, dev, device, 2 * args.batch)
        info["epochs"][snapshot] = dict(dev=result, loss=losses)
        if result["utility"] > best:
            info["best"] = snapshot
            best = result["utility"]
        print(snapshot, result["macro"], flush=True)
        info["complete"] = epoch == args.epochs
        save_json(args.output / "history.json", info)
    if args.publish and chinese:
        counts_train.publish(args.output)
    elif args.publish:
        publish(args.output, args.direct, windows=windows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--direct", action="store_true", help="Supplementary raw text reader")
    inputs.add_argument("--passages", action="store_true", help="Independent normalized excerpt reader")
    p.add_argument("--base")
    p.add_argument("--domains", nargs="+", choices=DOMAINS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cap", type=int, default=2600)
    p.add_argument("--dev-cap", type=int, default=96)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--accumulate", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--skip-zero", action="store_true")
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.output is None:
        args.output = Path(
            "work/passage-lora" if args.passages else "work/direct" if args.direct else "work/lora"
        )
    train(args)
