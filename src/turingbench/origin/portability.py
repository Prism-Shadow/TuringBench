"""Single-material forwards vs the saved batch, using the same thresholds and a fixed sample."""

from __future__ import annotations

import argparse
import platform
import time
from collections import Counter
from statistics import mean

from . import decision, decoder, direct, direct_eval, evidence, predictions, segments
from .catalog import (
    DOMAINS,
    RESULTS,
    STUDIES,
    load_json,
    matrix,
    save_json,
    sha256,
    vector,
)
from .classify import Detector, artifacts
from .common import read, uid, write
from .writing import TEXT_DOMAINS, features

HOME = RESULTS / "portability"
N = 16


def sample(d):
    return sorted(matrix(d, ["test"]), key=lambda r: uid("deployment", d, r["case"]))[:N]


def prompts(d, rows, detector, ref, s):
    if detector.engine == "direct":
        keys = {v["case"] for v in rows}
        src = next(k for k, ds in STUDIES.items() if d in ds)
        text = {r["case"]: r for r in read(f"work/{src}.jsonl.gz") if r["case"] in keys}
        if set(text) != keys:
            raise ValueError("Missing direct sample")
    for row in rows:
        for i, x in enumerate(row["x"]):
            if detector.engine == "lora":
                queries = [evidence.table(ref, x)]
            else:
                raw = text[row["case"]][("human", "ai")[i]]
                if vector(s["columns"], features(raw)) != x:
                    raise ValueError("Changed original material")
                problem = segments.segment(raw, detector.codec.tok.backend_tokenizer)
                queries = [problem]
                if len(problem["parts"]) > 1:
                    queries.extend(segments.drop(problem, j) for j in range(len(problem["parts"])))
            yield row, i, queries


def verdict(answer, cal, flags, extra):
    p = evidence.calibrated(answer["margin"], cal)
    if extra:
        audit = segments.checks(answer["codes"], answer["margin"], answer["removed"])
        flags = flags + segments.support_flags(audit, p)
    return dict(
        codes=answer["codes"],
        margin=answer["margin"],
        probability=p,
        high=p > cal["high"],
        decision=decision.decide(cal, p, p, flags)[0],
    )


def compare(detector, d):
    engine, device = detector.engine, detector.device
    raw = engine == "direct"
    rows = sample(d)
    s, ref, cfg, _ = artifacts(d)
    cal = (direct.artifacts(d)[0] if raw else cfg)[engine]
    saved = direct_eval.replay(d) if raw else predictions.replay(d)
    for r, i, tasks in prompts(d, rows, detector, ref, s):
        before = saved[r["case"]]["x"][i] if raw else saved[uid(evidence.VERSION, d, r["x"][i])]
        results = decoder.predict(detector.model, detector.codec, d, tasks, device, 8 if raw else 1)
        now = dict(results[0], removed=[v["margin"] for v in results[1:]])
        flags = decision.test_flags(r, i, s, ref, cfg["languages"])
        yield dict(
            domain=d,
            case=r["case"],
            group=r["group"],
            side=i,
            batch=verdict(before, cal, flags, raw),
            single=verdict(now, cal, flags, raw),
        )


def stamp(engine):
    model = segments.ADAPTER if engine == "direct" else decoder.ADAPTER
    return sha256(model / "adapter_model.safetensors")


def path(engine, device):
    return HOME / f"{engine}-{device}.jsonl.gz"


def infer(args):
    import peft
    import torch
    import transformers

    model = Detector(args.stage, args.device, args.base)
    model.prepare()
    torch.set_num_threads(args.threads)
    dest = path(args.stage, args.device)
    out = []
    start = time.perf_counter()
    for d in DOMAINS:
        if args.stage == "direct" and d not in TEXT_DOMAINS:
            continue
        out.extend(compare(model, d))
        print(d, len(out), round(time.perf_counter() - start, 2), flush=True)
    write(dest, out)
    save_json(
        dest.with_suffix(".meta.json"),
        dict(
            checkpoint=stamp(args.stage),
            sha256=sha256(dest),
            torch=str(torch.__version__),
            platform=platform.system(),
            python=platform.python_version(),
            transformers=transformers.__version__,
            peft=peft.__version__,
            dtype=str(next(model.model.parameters()).dtype),
            device=args.device,
            threads=args.threads,
        ),
    )


def stats(rows):
    pairs = [(r["batch"], r["single"]) for r in rows]
    changes = sorted(abs(a["probability"] - b["probability"]) for a, b in pairs)
    return dict(
        n=len(rows),
        groups=len(set(r["group"] for r in rows)),
        mae=mean(changes),
        p95_absolute=changes[(95 * len(changes) + 99) // 100 - 1],
        maximum=max(changes),
        codes_identical=mean(a["codes"] == b["codes"] for a, b in pairs),
        decision_identical=mean(a["decision"] == b["decision"] for a, b in pairs),
        flips=sum({a["decision"], b["decision"]} == {"human", "model"} for a, b in pairs),
        changes=Counter(
            a["decision"] + "->" + b["decision"] for a, b in pairs if a["decision"] != b["decision"]
        ),
        high_changed=sum(a["high"] != b["high"] for a, b in pairs),
    )


def summary():
    result = {}
    for engine in ("lora", "direct"):
        domains = DOMAINS if engine == "lora" else sorted(TEXT_DOMAINS)
        keys = [(r["case"], side) for d in domains for r in sample(d) for side in (0, 1)]
        for device in ("cuda", "cpu"):
            dest = path(engine, device)
            deps = load_json(dest.with_suffix(".meta.json"))
            rows = list(read(dest))
            if (
                deps["sha256"] != sha256(dest)
                or deps["checkpoint"] != stamp(engine)
                or [(r["case"], r["side"]) for r in rows] != keys
            ):
                raise ValueError("Wrong portability sample")
            if device == "cuda":
                expected = [v["batch"] for v in rows]
            elif expected != [v["batch"] for v in rows]:
                raise ValueError("Changed reference results")
            by_domain = {d: stats([r for r in rows if r["domain"] == d]) for d in domains}
            result[f"{engine}-{device}"] = dict(overall=stats(rows), domains=by_domain)
            print(engine, device, stats(rows), flush=True)
    save_json(RESULTS / "portability.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("lora", "direct", "summary"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--base")
    a = p.parse_args()
    if a.stage == "summary":
        summary()
    else:
        infer(a)
