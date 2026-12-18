"""Measure the installed single-item reader against the 36-domain batch archive, without adjusting it."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from statistics import fmean, median

from . import counts as c
from . import counts_infer as run
from . import counts_reader as reader
from .catalog import CORE, EXTRA, RESULTS, load_json, save_json, sha256
from .common import dump, read, write

STORAGE = RESULTS / "counts" / "portability"
DEVICES = ("cpu", "cuda")
GROUPS = {
    "core": tuple(CORE),
    "extensions": tuple(sorted(EXTRA)),
    "genres": tuple(d for d in c.NAMES if d not in CORE and d not in EXTRA),
}


def path(device):
    return STORAGE / (device + ".jsonl.gz")


def signature(device):
    spec = load_json(c.TRAINING)
    digest = sha256(c.ADAPTER / "adapter_model.safetensors")
    if not spec["complete"] or spec["adapter_sha256"] != digest:
        raise ValueError("Adapter is incomplete")
    return dict(
        device=device,
        training=sha256(c.TRAINING),
        adapter=digest,
        inventory=sha256(c.INVENTORY),
        batch=3,
        threads=4,
        pairs_per_domain=run.GREEDY_CAP,
    )


def samples(d):
    matrix = list(c.matrix(d))
    if c.fingerprint(d, matrix) != load_json(c.INVENTORY)["datasets"][d]["sample"]:
        raise ValueError("Input tables changed")
    ref = c.reference(d)
    rows = c.draw(matrix, "test", run.GREEDY_CAP)
    if len(rows) != run.GREEDY_CAP or len({t["case"] for t in rows}) != len(rows):
        raise ValueError("Expected the complete sample")
    for row in rows:
        for tag, x in zip(run.DIRECT, row["x"], strict=True):
            cells = c.clues(ref, x)
            messages = {k: c.generate(d, v) for k, v in c.variants(cells)}
            key = dict(
                domain=d,
                case=row["case"],
                tag=tag,
                split="test",
                input=hashlib.sha256(dump(messages).encode()).hexdigest()[:32],
            )
            yield key, messages, False, cells, row["group"], row["lang"]


def infer(device):
    import torch

    from .decoder import load_adapter

    stamp = signature(device)
    torch.set_num_threads(stamp["threads"])
    model, tok = load_adapter(device=device, adapter=c.ADAPTER)
    codec = run.Chinese(tok)
    print(device, next(model.parameters()).dtype, flush=True)

    def generate():
        for d in c.NAMES:
            for item in samples(d):
                pred = next(run.batch_scores(model, codec, [item], device, 3, 1))
                run.validate(pred, *item[:3])
                yield pred
            print(device, d, flush=True)

    write(path(device), generate())
    save_json(STORAGE / (device + ".json"), dict(settings=stamp, predictions=sha256(path(device))))


def compare(a, b, cells, params):
    v, w = [reader.observed(cells, s)["chinese"] for s in (a, b)]
    first, second = [reader.decide(x, params) for x in (v, w)]
    x, y = first["direction"], second["direction"]
    evidence = [first["checked"][k] != second["checked"][k] for k in first["checked"]]
    t, q = a["full"], b["full"]
    if t["tokens"] != q["tokens"]:
        raise ValueError("Checked spans of different lengths")
    return dict(
        reference_verdict=x,
        target_verdict=y,
        p=first["p"],
        new_p=second["p"],
        absolute=abs(first["p"] - second["p"]),
        margin_change=abs(v["raw"] - w["raw"]),
        original_corrected=t["corrections"] > 0,
        new_corrected=q["corrections"] > 0,
        correction_flip=(t["corrections"] == 0) != (q["corrections"] == 0),
        changes_to_count=t["corrections"] != q["corrections"],
        different_choice=t["choice"] != q["choice"],
        changed=x != y,
        opposite={x, y} == {"model", "human"},
        to_uncertain=x != y and y == reader.ABSTAIN,
        from_uncertain=x != y and x == reader.ABSTAIN,
        any_ablation_change=any(evidence),
        evidence=len(evidence),
        ablation_change=sum(evidence),
        tail_change=any(
            (first["tail"][k] <= reader.ALPHA) != (second["tail"][k] <= reader.ALPHA) for k in c.DIRECTIONS
        ),
    )


def summarize(lst):
    fields = (
        "original_corrected",
        "new_corrected",
        "correction_flip",
        "changes_to_count",
        "different_choice",
        "changed",
        "opposite",
        "to_uncertain",
        "from_uncertain",
        "any_ablation_change",
        "evidence",
        "ablation_change",
        "tail_change",
    )
    n = len(lst)
    result = {k: sum(v[k] for v in lst) for k in fields}
    result.update(n=n, groups=len({v["group"] for v in lst}))
    for field in ("absolute", "margin_change"):
        values = sorted(v[field] for v in lst)
        result[field] = dict(
            mean=fmean(values), median=median(values), maximum=max(values), p95=values[(95 * n - 1) // 100]
        )
    result["over_one_point"] = sum(v["absolute"] > 0.01 for v in lst)
    result["over_five_points"] = sum(v["absolute"] > 0.05 for v in lst)
    for name in run.DIRECT:
        subset = [v for v in lst if v["tag"] == name]
        if len(subset) * 2 != n:
            raise ValueError("Unpaired observations")
        result[name] = dict(
            n=len(subset),
            decisions=dict(Counter(z["reference_verdict"] + "_" + z["target_verdict"] for z in subset)),
        )
    if result["changed"] != result["opposite"] + result["to_uncertain"] + result["from_uncertain"]:
        raise ValueError("Direction changes do not partition")
    return result


def summary():
    data = {}
    for device in DEVICES:
        stamp = load_json(STORAGE / (device + ".json"))
        if stamp != dict(settings=signature(device), predictions=sha256(path(device))):
            raise ValueError("Unexpected single-sample checkpoint or outputs")
        data[device] = iter(read(path(device)))
    comparison = defaultdict(list)
    for d in c.NAMES:
        _, report, _ = reader.resources(d)
        params = report["parameters"]["chinese"]
        batch = [v for v in read(c.path(d, "raw")) if v["free"] is not None]
        archived = {(v["case"], v["tag"]): v for v in batch}
        if len(batch) != len(archived) or len(batch) != run.GREEDY_CAP * 2:
            raise ValueError("Changed autoregressive sample set")
        for key, messages, free, cells, g, _ in samples(d):
            saved = archived.pop((key["case"], key["tag"]))
            run.validate(saved, {k: v for k, v in key.items() if k != "domain"}, messages, True)
            single = {}
            for device, source in data.items():
                r = next(source, None)
                if r is None:
                    raise ValueError("Incomplete single-item replay")
                run.validate(r, key, messages, free)
                single[device] = r["output"]
                changes = compare(saved["output"], r["output"], cells, params)
                comparison[device].append(dict(**key, group=g, **changes))
            between = compare(single["cpu"], single["cuda"], cells, params)
            comparison["cpu_to_cuda"].append(dict(**key, group=g, **between))
        if archived:
            raise ValueError("Uncompared examples")
    if any(next(source, None) is not None for source in data.values()):
        raise ValueError("Extra prediction")
    out = {}
    for device, rows in comparison.items():
        out[device] = dict(
            overall=summarize(rows),
            panels={
                k: summarize([r for r in rows if r["domain"] in domains]) for k, domains in GROUPS.items()
            },
            domains={d: summarize([r for r in rows if r["domain"] == d]) for d in c.NAMES},
            changes=[
                {
                    k: r[k]
                    for k in (
                        "domain",
                        "case",
                        "tag",
                        "reference_verdict",
                        "target_verdict",
                        "p",
                        "new_p",
                        "tail_change",
                        "any_ablation_change",
                    )
                }
                for r in rows
                if r["changed"]
            ],
        )
        print(device, out[device]["overall"])
    save_json(STORAGE / "summary.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=(*DEVICES, "summary"))
    mode = cli.parse_args().mode
    if mode == "summary":
        summary()
    else:
        infer(mode)
