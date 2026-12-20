"""A training intervention with fixed data, label loss, prefix length, batch order and optimizer."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from . import cue_probe, decoder, direct, evidence, segments
from .catalog import ARTIFACTS, RESULTS, load_json, matrix, save_json, sha256
from .common import SEED, read, write
from .writing import TEXT_DOMAINS

ROOT = RESULTS / "supervision"
PRIVATE = Path("work/supervision")
EMPTY = "XXXX"
SEEDS = (SEED, 117731)
ARMS = ("evidence", "constant")
EPOCH = "epoch-2"


def mask(codec, samples):
    """Keep source and EOS loss coefficients absolute, zero all earlier positions."""
    if len(codec.weights) != 6 or any(len(y) != 5 for _, y in samples):
        raise ValueError("Expected four evidence positions and one label")
    codec.normalizer = codec.weights
    codec.weights = (0.0, 0.0, 0.0, 0.0, *codec.weights[4:])
    fixed = codec.answer(EMPTY)
    return [(x, fixed + y[4:]) for x, y in samples]


def constant_quality(model, codec, development, device, batch_size):
    import numpy as np

    from .metrics import roc

    model.eval()
    table = {}
    for d, tasks in development.items():
        y = np.array([v[3] for v in tasks])
        z = []
        for start in range(0, len(tasks), batch_size):
            seqs = [v[1] for v in tasks[start : start + batch_size]]
            z.extend(cue_probe.last_token(model, codec, seqs, [EMPTY] * len(seqs), device))
        z = np.asarray(z)
        table[d] = dict(n=len(y), auc=roc(y, z), log_loss=float(np.logaddexp(0, z * (1 - 2 * y)).mean()))
    macro = {k: float(np.mean([v[k] for v in table.values()])) for k in ("auc", "log_loss")}
    return dict(utility=macro["auc"], macro=macro, domains=table)


def tag(engine, arm, seed):
    if engine not in cue_probe.VERSIONS or arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unexpected experiment")
    return f"{engine}-{arm}-{seed}"


def primary(engine):
    return load_json(ARTIFACTS / ("training.json" if engine == "table" else "training-direct.json"))


def historical(arm, seed):
    return arm == "evidence" and seed == SEED


def train(engine, arm, seed):
    from .finetune import train as fit

    name = tag(engine, arm, seed)
    if historical(arm, seed):
        raise ValueError("Original evidence model is already trained")
    original = primary(engine)
    directory = PRIVATE / name
    if (directory / "history.json").exists() and load_json(directory / "history.json").get("complete"):
        print("Already trained", name, flush=True)
    else:
        settings = dict(original["settings"], output=directory, base=None, domains=None, publish=False)
        fit(argparse.Namespace(**settings), seed=seed, constant=arm == "constant")
    info = load_json(directory / "history.json")
    info.update(
        adapter_sha256=sha256(directory / EPOCH / "adapter_model.safetensors"),
        used=EPOCH,
        arm=arm,
        engine=engine,
    )
    validate(info, original, engine, arm, seed)
    save_json(ROOT / (name + ".json"), info)


def validate(info, original, engine, arm, seed):
    if (
        not info["complete"]
        or info["seed"] != seed
        or info.get("used") != EPOCH
        or info["arm"] != arm
        or info["engine"] != engine
        or EPOCH not in info["epochs"]
        or info["version"] != original["version"] + ("-constant" if arm == "constant" else "")
    ):
        raise ValueError("Unexpected training history")
    for k in ("data", "base", "revision", "settings", "trainable", "length_sum"):
        if info[k] != original[k]:
            raise ValueError(f"Training mismatch in {k}")
    if original["best"] != EPOCH or original["seed"] != SEED:
        raise ValueError("Expected frozen two-epoch primary")


def training(engine, arm, seed):
    base = primary(engine)
    if historical(arm, seed):
        info = dict(base, arm=arm, engine=engine, used=EPOCH)
    else:
        info = load_json(ROOT / (tag(engine, arm, seed) + ".json"))
    validate(info, base, engine, arm, seed)
    return info


def material(d, engine, tok):
    """Rebuild the old, masked primary versions. Additional generators are test-only."""
    from . import challenge_eval, challenge_pack
    from .fragments import pairs

    selected = matrix(d, ["cal", "test"])
    if engine == "table":
        ref = load_json(ARTIFACTS / "reference" / (d + ".json"))["reference"]
        other = (
            {v["case"]: v["x"] for v in challenge_eval.records(d) if v["split"] == "test"}
            if d in TEXT_DOMAINS
            else {}
        )
    else:
        raw = {r["case"]: r for r in pairs(d) if r["split"] in ("cal", "test")}
        if sha256(challenge_pack.PRIVATE) != load_json(RESULTS / "challenge-inputs.json")["digest"]:
            raise ValueError("Changed generator cache")
        other = {
            v["case"]: v["variants"]
            for v in read(challenge_pack.PRIVATE)
            if v["domain"] == d and v["split"] == "test"
        }
    for r in selected:
        key = r["case"]
        additional = other.pop(key) if d in TEXT_DOMAINS and r["split"] == "test" else {}
        if engine == "table":
            both = dict(zip(("human", "ai"), r["x"], strict=True))
            both.update(additional)
            values = {k: evidence.table(ref, x) for k, x in both.items()}
        else:
            record = raw.pop(key)
            if record["group"] != r["group"] or record["split"] != r["split"]:
                raise ValueError("Mismatched private inputs")
            both = dict(human=record["human"], ai=record["ai"], **additional)
            values = {k: segments.segment(x, tok.backend_tokenizer) for k, x in both.items()}
        if r["split"] == "cal" and set(values) != {"human", "ai"}:
            raise ValueError("Additional generator used for calibration")
        yield key, values
    if other or (engine == "direct" and raw):
        raise ValueError("Dangling inputs")


def score(model, codec, d, items, arm, device, batch):
    jobs = [(k, s, r[s]) for k, r in items for s in sorted(r)]
    probes = [v[2] for v in jobs]
    enc = codec.encode(d, probes)
    order = sorted(range(len(enc)), key=lambda j: len(enc[j]))
    result = {k: {} for k, _ in items}
    for start in range(0, len(order), batch):
        active = order[start : start + batch]
        encoded = [enc[i] for i in active]
        values = cue_probe.last_token(model, codec, encoded, [EMPTY] * len(active), device)
        if arm == "evidence":
            output = decoder.decode(model, codec, [probes[i] for i in active], encoded, device)
        for j, i in enumerate(active):
            key, side, _ = jobs[i]
            row = {"empty": values[j]}
            if arm == "evidence":
                row.update(margin=output[j]["margin"], codes=output[j]["codes"])
            result[key][side] = row
    return result


def infer(engine, arm, seed, device="cuda", batch=32):
    import torch

    torch.set_num_threads(4)
    name = tag(engine, arm, seed)
    info = training(engine, arm, seed)
    root = PRIVATE / name / EPOCH
    if historical(arm, seed):
        root = decoder.ADAPTER if engine == "table" else segments.ADAPTER
    if info["adapter_sha256"] != sha256(root / "adapter_model.safetensors"):
        raise ValueError("Unknown training artifact")
    model, tok = decoder.load_adapter(device=device, adapter=root)
    codec = (decoder.Codec if engine == "table" else direct.PassageCodec)(tok)
    started = time.monotonic()
    for d in cue_probe.VERSIONS[engine]:
        dest = ROOT / name / f"{d}.jsonl.gz"
        meta = ROOT / name / f"{d}.json"
        sig = dict(
            domain=d,
            run=name,
            weights=info["adapter_sha256"],
            batch=batch,
            challenge=sha256(RESULTS / "challenge-inputs.json"),
            source=sha256(ARTIFACTS / "reference" / (d + ".json")),
        )
        if dest.exists() and meta.exists() and load_json(meta) == dict(sig, sha256=sha256(dest)):
            print(name, d, "cached", flush=True)
            continue
        tasks = list(material(d, engine, tok))
        values = score(model, codec, d, tasks, arm, device, batch)
        write(dest, (dict(case=k, scores=v) for k, v in values.items()))
        save_json(meta, dict(sig, sha256=sha256(dest)))
        print(name, d, len(tasks), round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "infer"])
    parser.add_argument("engine", choices=cue_probe.VERSIONS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    a = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if a.action == "train":
        train(a.engine, a.arm, a.seed)
    else:
        infer(a.engine, a.arm, a.seed, a.device, a.batch)
