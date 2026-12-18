"""Qwen3 SFT with loss on verified Chinese explanations and a separate prediction of origin."""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from . import counts as c
from .catalog import DOMAINS, load_json, save_json, sha256
from .common import SEED, read
from .counts_tokens import predictions
from .decoder import positions

EOS_WEIGHT = 0.1


def prepare(codec):
    inv = load_json(c.INVENTORY)
    if (
        inv["version"] != c.VERSION
        or inv["sha256"] != sha256(c.CORPUS)
        or set(inv["datasets"]) != set(c.NAMES)
        or [inv["cap"], inv["dev_cap"]] != [c.TRAIN_CAP, c.DEV_CAP]
    ):
        raise ValueError("Stale count supervision")
    samples = []
    seen = Counter()
    iterator = iter(read(c.CORPUS))
    while rows := list(islice(iterator, 256)):
        pairs = []
        for r in rows:
            prompt, reason = c.generate(r["domain"], r["cells"])
            if (
                r["domain"] not in DOMAINS
                or r["side"] not in (0, 1)
                or r["prompt"] != prompt
                or r["target"] != reason + c.CHOICES[r["side"]]
                or r["fold"] != c.fold(r["group"])
            ):
                raise ValueError("Inconsistent evidence or label")
            pairs.append((prompt, reason))
            seen[r["domain"]] += 1
        for r, (x, y) in zip(rows, codec.encode(pairs), strict=True):
            samples.append((x, y + [codec.ids[r["side"]]]))
    if len(samples) != inv["rows"]:
        raise ValueError("Wrong supervision size")
    development = {}
    for domain in DOMAINS:
        info = inv["datasets"][domain]
        ref = c.reference(domain)
        subset = c.draw(c.matrix(domain), "dev", c.DEV_CAP)
        if len(subset) != info["development"] or 2 * info["selected"] != seen[domain] or not subset:
            raise ValueError("Unexpected development or training subset")
        questions = [c.generate(domain, c.clues(ref, x)) for r in subset for x in r["x"]]
        development[domain] = [(item, i % 2) for i, item in enumerate(codec.encode(questions))]
    print("checked", len(samples), "samples", inv["dev_pairs"], "development pairs", flush=True)
    return samples, development, {d: inv["datasets"][d] for d in DOMAINS}


def language_loss(model, samples, codec, device):
    """Each row receives an equal weight, regardless of evidence length. Labels do not enter the prompt."""
    import torch
    import torch.nn.functional as F

    longest = max(len(y) for x, y in samples)
    if any(len(y) < 2 or y[-1] not in codec.ids for _, y in samples):
        raise ValueError("Missing reason or label")
    inputs, mask = codec.pad_left([x + y for x, y in samples], device)
    labels = torch.tensor(
        [[-100] * (longest - len(y)) + y + [codec.eos] for _, y in samples], dtype=torch.long, device=device
    )
    logits = model(
        input_ids=inputs,
        attention_mask=mask,
        position_ids=positions(mask),
        use_cache=False,
        logits_to_keep=longest + 1,
    ).logits
    # Flatten for fused contiguous CE without making an additional [batch,vocabulary,time] tensor.
    per = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none"
    ).view_as(labels)
    length = (labels[:, :-2] != -100).sum(-1)
    total = per[:, :-2].sum(-1) / length + per[:, -2] + EOS_WEIGHT * per[:, -1]
    return total.mean() / (2 + EOS_WEIGHT)


def quality(model, codec, development, device, batch_size):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    model.eval()
    cases = [(d, pair, label) for d, tasks in development.items() for pair, label in tasks]
    cases.sort(key=lambda r: sum(map(len, r[1])))
    groups = defaultdict(list)
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        predicted = predictions(model, codec, [row[1] for row in batch], device)
        for (d, _, y), res in zip(batch, predicted, strict=True):
            groups[d].append((y, res["margin"], res["corrections"], res["tokens"], res["choice"] is not None))
    scores = {}
    for d, rows in groups.items():
        y, z, errors, length, valid = np.asarray(rows).T
        scores[d] = dict(
            n=len(y),
            auc=float(roc_auc_score(y, z)),
            evidence_exact=float((errors == 0).mean()),
            token_accuracy=float(1 - errors.sum() / length.sum()),
            grammar=float(valid.mean()),
            log_loss=float(np.logaddexp(0, z * (1 - 2 * y)).mean()),
        )
    macro = {
        k: float(np.mean([s[k] for s in scores.values()])) for k in next(iter(scores.values())) if k != "n"
    }
    return dict(utility=macro["auc"] + 0.05 * macro["evidence_exact"], macro=macro, domains=scores)


def publish(output):
    info = load_json(output / "history.json")
    inv = load_json(c.INVENTORY)
    settings = info["settings"]
    if (
        set(info["data"]) != set(DOMAINS)
        or info["version"] != c.VERSION
        or not info["complete"]
        or info["seed"] != SEED
        or settings["epochs"] != 2
        or settings["rank"] != 8
        or settings["batch"] * settings["accumulate"] != 60
        or settings["lr"] != 0.00015
        or set(info["epochs"]) != {"epoch-1", "epoch-2"}
        or "untrained" not in info
        or info["best"] != max(sorted(info["epochs"]), key=lambda k: info["epochs"][k]["dev"]["utility"])
        or any(info["data"][d] != inv["datasets"][d] for d in DOMAINS)
    ):
        raise ValueError("Unexpected training data, model selection or settings")
    selected = output / info["best"]
    c.ADAPTER.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(selected / name, c.ADAPTER / name)
    info.update(
        adapter_sha256=sha256(c.ADAPTER / "adapter_model.safetensors"),
        config_sha256=sha256(c.ADAPTER / "adapter_config.json"),
        supervision=inv["sha256"],
        inventory=sha256(c.INVENTORY),
        loss=dict(evidence_mean=1, origin=1, eos=EOS_WEIGHT),
    )
    save_json(c.TRAINING, info)


if __name__ == "__main__":
    from .finetune import train

    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("work/counts-lora"))
    p.add_argument("--base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, choices=(1, 2, 3, 4, 5, 6), default=4)
    p.add_argument("--checkpointing", action="store_true")
    p.set_defaults(
        counts=True,
        direct=False,
        skip_zero=False,
        publish=True,
        domains=None,
        epochs=2,
        rank=8,
        lr=0.00015,
        cap=c.TRAIN_CAP,
        dev_cap=c.DEV_CAP,
    )
    args = p.parse_args()
    args.accumulate = 60 // args.batch
    train(args)
