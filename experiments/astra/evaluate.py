"""Frozen adapter audit with independent calibration, free decoding and transfer breakdown."""

from __future__ import annotations

import gc
import time

import torch
from core import (
    OUT,
    SEED,
    dump,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    save_rows,
    sha,
)
from corpus import DOCS, MATCHED, PAIRS
from discriminator import article, make_result, reference_text
from evidence import extract
from measurement import (
    calibrate,
    length_fit,
    length_predict,
    probability,
    score,
    slices,
)
from model import (
    ADAPTER,
    CALIBRATION,
    MODEL_ROOT,
    base,
    free_decode,
    open_adapter,
    predict,
    seed_all,
)
from scipy.special import expit
from supervision import REFERENCES, SFT, SYSTEM, token_check, view_path

RESULTS = OUT / "results"
BASELINES = {
    "margin": "p_ai",
    "baseline_logit": "p_statistics",
    "zero_logit": "p_base",
    "raw_logit": "p_plain",
    "masked_logit": "p_cues_only",
}
METHODS = [*BASELINES.values(), "p_length"]


def forward(model, tok, view, split, rows, zero=False):
    """Model consumes only prompt and analysis, with no annotations or label."""
    blind = [{k: r[k] for k in ("id", "prompt", "supervised_analysis")} for r in rows]
    before = time.monotonic()
    if zero:
        got = predict(model, tok, blind)
        for r in rows:
            r["zero_logit"] = got[r["id"]]["margin"]
        print("base", view, split, len(rows), "seconds", round(time.monotonic() - before), flush=True)
    else:
        for kind, field in (("evidence", "margin"), ("plain", "raw_logit"), ("cues_only", "masked_logit")):
            got = predict(model, tok, blind, kind=kind)
            for r in rows:
                pred = got[r["id"]]
                r[field] = pred["margin"]
                if kind == "evidence":
                    r["class_mass"] = pred["class_mass"]
            print(
                "adapter",
                view,
                split,
                kind,
                len(rows),
                "seconds",
                round(time.monotonic() - before),
                flush=True,
            )


def validate_files():
    cfg = load(MODEL_ROOT / "training.json")
    require(
        hash_file(ADAPTER / "adapter_model.safetensors") == cfg["selected"]["weights_sha256"],
        "adapter mismatch",
    )
    require(hash_file(SFT / "manifest.json") == cfg["sft_sha256"], "dataset changed")
    require(hash_file(REFERENCES) == load(SFT / "manifest.json")["reference_sha256"], "reference mismatch")
    for view in ("full", "matched"):
        for split in ("cal", "test"):
            require(
                hash_file(view_path(split, view))
                == load(SFT / "manifest.json")["by_split"][f"{view}-{split}"]["sha256"],
                "tampered split",
            )
    return cfg


def tag(calibration, view, subset):
    for r in subset:
        for k, key in BASELINES.items():
            r[key] = probability(
                r[k], calibration[view] if k == "margin" else calibration["baselines"][view][k]
            )
        r["p_uncalibrated"] = float(expit(r["margin"]))
        r["p_length"] = length_predict(calibration["length"], r)


def saved_row(r):
    return {
        k: v
        for k, v in r.items()
        if k not in ("prompt", "supervised_analysis", "answer", "observations", "source_weight", "fold")
    }


def free_audit(model, tok, records, originals, calibration):
    # Decode only on the original full-document test input, without teacher forcing.
    queue = sorted(records, key=lambda r: (len(r["prompt"]), r["id"]))
    checks = []
    details = []
    for start in range(0, len(queue), 42):
        group = queue[start : start + 42]
        blind = [dict(id=r["id"], prompt=r["prompt"]) for r in group]
        outputs = free_decode(model, tok, blind)
        for row in group:
            raw = outputs[row["id"]]
            doc = originals[row["id"]]
            metrics, spans = extract(doc["text"], doc["lang"], True)
            require(all(metrics[e["key"]] == e["value"] for e in row["observations"]), "source mismatch")
            result = make_result(row, spans, calibration["full"], row, raw)
            audit = result["free_generation"]
            label = audit["label"]
            rec = dict(
                id=row["id"],
                **audit,
                generated_sha256=sha(raw["text"]),
                label_correct=label == row["answer"] if label else None,
                label_agrees_with_p=(label == "模型") == bool(row["p_ai"] >= 0.5) if label else None,
                lang=row["lang"],
                phase=row["phase"],
            )
            checks.append(rec)
            details.append(
                dict(
                    id=row["id"],
                    p_ai=result["p_ai"],
                    analysis=result["analysis"],
                    source=result["source"],
                    leading_cues_conflict=result["leading_cues_conflict"],
                    examples=[reference_text(e) for e in result["evidence"]],
                    evidence=result["evidence"],
                    warning=result["warning"],
                )
            )
        print(
            "unconstrained",
            len(checks),
            "of",
            len(records),
            "verified",
            sum(c["verified"] for c in checks),
            flush=True,
        )
    save_rows(RESULTS / "native_check.jsonl", checks)
    save_rows(RESULTS / "test_details.jsonl.gz", details)

    def counts(seq):
        n = len(seq)
        fields = ("closed", "faithful", "parseable", "verified", "label_correct", "label_agrees_with_p")
        return dict(records=n, **{k: sum(1 for r in seq if r[k]) for k in fields})

    return {
        k: counts(checks if k == "all" else [c for c in checks if c["lang"] == k])
        for k in ("all", "zh", "en")
    }


def evaluate():
    seed_all()
    started = time.monotonic()
    cfg = validate_files()
    data = {"full": index(DOCS), "matched": index(MATCHED)}
    pairs = [p for p in read(PAIRS) if p["split"] == "test"]
    all_rows = {}
    for view, items in data.items():
        all_rows[view] = {}
        for split in ("cal", "test"):
            seq = list(read(view_path(split, view)))
            for r in seq:
                item = items[r["id"]]
                require(item["y"] == r["y"] and item["split"] == r["split"] == split, "link mismatch")
                r["units"] = item["units"]
            all_rows[view][split] = seq
    zero, tok = base()
    zero.eval()
    for view in all_rows:
        for split, items in all_rows[view].items():
            forward(zero, tok, view, split, items, True)
    del zero
    gc.collect()
    torch.cuda.empty_cache()
    local, tok = open_adapter()
    print("adapter reloaded", cfg["selected"]["weights_sha256"], token_check(tok), flush=True)
    # Fit every score transform solely on calibration. Do not optimize any setting on test.
    lengths = length_fit([r for r in data["full"].values() if r["split"] == "train"])
    calibration = dict(
        baselines={},
        length=lengths,
        reference_sha256=hash_file(REFERENCES),
        weights_sha256=cfg["selected"]["weights_sha256"],
        system_sha256=sha(SYSTEM),
    )
    for view in all_rows:
        cal = all_rows[view]["cal"]
        forward(local, tok, view, "cal", cal)
        calibration[view] = calibrate(cal, "margin")
        calibration["baselines"][view] = {k: calibrate(cal, k) for k in BASELINES if k != "margin"}
        tag(calibration, view, cal)
        save_rows(RESULTS / f"{view}_cal.jsonl", map(saved_row, cal))
    save(CALIBRATION, calibration)
    results = {
        "methods": METHODS,
        "bootstrap": 1500,
        "unit": "known byline or document group",
        "seed": SEED,
        "checks": dict(
            weights_sha256=cfg["selected"]["weights_sha256"], calibration_sha256=hash_file(CALIBRATION)
        ),
    }
    for view in all_rows:
        cases = all_rows[view]["test"]
        forward(local, tok, view, "test", cases)
        tag(calibration, view, cases)
        save_rows(RESULTS / f"{view}_test.jsonl", map(saved_row, cases))
        results[view] = slices(cases, pairs, view, METHODS)
        results[view]["uncalibrated"] = score(cases, "p_uncalibrated")
        if view == "matched":
            require(abs(results[view]["all"]["methods"]["p_length"]["auc"] - 0.5) < 1e-8, "length mismatch")
        print("test", view, dump(results[view]["all"]["methods"]["p_ai"]), flush=True)
    # Check that re-extracting a held-out input with the CLI path yields an identical blind prompt.
    refs = load(REFERENCES)
    tested = 0
    for row in all_rows["full"]["test"]:
        original = data["full"][row["id"]]
        reproduced = article(original["text"], tok, refs)
        require(
            row["prompt"] == reproduced["prompt"]
            and row["supervised_analysis"] == reproduced["supervised_analysis"],
            "CLI drift",
        )
        tested += 1
    results["checks"]["reproduced_prompts"] = tested
    results["native"] = free_audit(local, tok, all_rows["full"]["test"], data["full"], calibration)
    results["elapsed"] = round(time.monotonic() - started)
    save(RESULTS / "metrics.json", results)
    print("native", dump(results["native"]), flush=True)


if __name__ == "__main__":
    evaluate()
