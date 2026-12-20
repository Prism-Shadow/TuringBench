"""Run the frozen detector on the supplemental session drafts. No fitting or calibration."""

import statistics

from core import (
    CODEX,
    OUT,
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
from corpus import DOCS, PAIRS, integrity
from discriminator import article, make_result, reference_text
from measurement import probability, summary
from model import ADAPTER, CALIBRATION, free_decode, open_adapter, predict, seed_all
from supervision import REFERENCES, SYSTEM, TEXT_LABELS
from supplement import PLAN, RECEIPTS, SUP, plan

RESULTS = OUT / "results"


def run():
    seed_all()
    plan()
    cal = load(CALIBRATION)
    require(
        cal["weights_sha256"]
        == hash_file(ADAPTER / "adapter_model.safetensors")
        == load(PLAN)["weights_sha256"]
        and cal["reference_sha256"] == hash_file(REFERENCES)
        and cal["system_sha256"] == sha(SYSTEM),
        "frozen model changed",
    )
    ref = load(REFERENCES)
    model, tok = open_adapter()
    primary = [p for p in read(PAIRS) if p["split"] == "test" and p["track"] == "astra"]
    second = list(read(SUP / "pairs.jsonl"))
    pairs = primary + second
    require(len({p["source_id"] for p in pairs}) == len(pairs), "overlap between primary and additional test")
    checks, details = [], []
    for view, name in (("full", "documents.jsonl.gz"), ("matched", "matched.jsonl.gz")):
        docs = index(SUP / name)
        require(all(d["split"] == "test" for d in docs.values()), "test only")
        jobs = {}
        for d in docs.values():
            rec = article(d["text"], tok, ref)
            require(
                rec["text_sha256"] == d["text_sha256"] and rec["units"] == d["units"], "blind input mismatch"
            )
            rec["id"] = d["id"]
            jobs[rec["id"]] = rec
        inputs = [{k: d[k] for k in ("id", "prompt", "supervised_analysis")} for d in jobs.values()]
        predictions = predict(model, tok, inputs, budget=7600)
        rows = []
        for docid, d in docs.items():
            r = predictions[docid]
            rows.append(
                {k: v for k, v in d.items() if k != "text"}
                | dict(
                    margin=r["margin"], p_ai=probability(r["margin"], cal[view]), class_mass=r["class_mass"]
                )
            )
        save_rows(SUP / f"{view}_test.jsonl", rows)
        print("scored", view, len(rows), flush=True)
        if view != "full":
            continue
        queue = sorted(jobs.values(), key=lambda x: len(x["prompt"]))
        for i in range(0, len(queue), 28):
            sub = queue[i : i + 28]
            outputs = free_decode(
                model, tok, [dict(id=d["id"], prompt=d["prompt"]) for d in sub], budget=8700
            )
            for record in sub:
                key = record["id"]
                d = docs[key]
                result = make_result(record, record["spans"], cal["full"], predictions[key], outputs[key])
                audit = result["free_generation"]
                for cue in result["evidence"]:
                    for span in cue["examples"]:
                        require(d["text"][span["start"] : span["end"]] == span["quote"], "quote drift")
                checks.append(
                    dict(
                        id=key,
                        **audit,
                        generated_sha256=sha(outputs[key]["text"]),
                        label_correct=audit["label"] == TEXT_LABELS[d["y"]],
                        label_agrees_with_p=audit["label"] == TEXT_LABELS[int(result["p_ai"] >= 0.5)],
                        lang=d["lang"],
                        phase=d["phase"],
                    )
                )
                details.append(
                    dict(
                        id=key,
                        **{
                            k: result[k]
                            for k in (
                                "p_ai",
                                "analysis",
                                "source",
                                "evidence",
                                "warning",
                                "leading_cues_conflict",
                            )
                        },
                        examples=[reference_text(e) for e in result["evidence"]],
                    )
                )
            print("decoded", len(checks), flush=True)
        save_rows(SUP / "native_check.jsonl", checks)
        save_rows(SUP / "test_details.jsonl.gz", details)
    report()


def report():
    primary = [p for p in read(PAIRS) if p["split"] == "test" and p["track"] == "astra"]
    extra = list(read(SUP / "pairs.jsonl"))
    pairs = primary + extra
    docs = {**index(DOCS), **index(SUP / "documents.jsonl.gz")}
    new = [r for r in read(SUP / "documents.jsonl.gz") if r["y"]]
    main = index(DOCS)
    require(all(r["id"] not in main and r["model"] == CODEX for r in new), "extra attribution mismatch")
    pooled = [*main.values(), *new]
    allpairs = [*read(PAIRS), *extra]
    integrity(pooled, allpairs)
    save_rows(SUP / "all-documents.jsonl.gz", pooled)
    save_rows(SUP / "all-pairs.jsonl", allpairs)
    # Descriptive secondary view only. All original labels and scores remain frozen.
    issues = []
    keep = []
    for item in allpairs:
        if item["source_id"] == "fe02befe04aaf35336fb3aec":
            reason = "OI Wiki 贡献指南被解读为 HTC 手机题材"
        elif item["id"] == "55b76e280d5173901ef24c30":
            reason = "编辑器教程转为快速排序教程"
        else:
            keep.append(item)
            continue
        issues.append(dict(id=item["id"], source_id=item["source_id"], reason=reason))
    save_rows(SUP / "pairs-reviewed.jsonl", keep)
    save(
        SUP / "topic-exceptions.json",
        dict(
            removed=issues,
            original=len(allpairs),
            kept=len(keep),
            note="Only known mismatches excluded. Not a claim that every remaining pair was manually verified.",
        ),
    )
    save_rows(
        SUP / "astra-102-pairs.jsonl.gz",
        (
            dict(
                **p,
                historical=docs[p["human_id"]],
                generated=docs[p["ai_id"]],
                wave="post_training" if p in extra else "primary",
            )
            for p in allpairs
            if p["track"] == "astra"
        ),
    )
    oldfull = index(RESULTS / "full_test.jsonl")
    newfull = index(SUP / "full_test.jsonl")
    oldmatched = list(read(RESULTS / "matched_test.jsonl"))
    newmatched = list(read(SUP / "matched_test.jsonl"))
    native = {**index(RESULTS / "native_check.jsonl"), **index(SUP / "native_check.jsonl")}
    metrics = {}
    repeated = [abs(r["p_ai"] - oldfull[k]["p_ai"]) for k, r in newfull.items() if not r["y"]]
    for name, group in [
        ("primary", primary),
        ("additional", extra),
        ("all", pairs),
        *((kind, [p for p in pairs if p["domain"] == kind]) for kind in sorted({p["domain"] for p in pairs})),
    ]:
        ids = {p[k] for p in group for k in ("ai_id", "human_id")}
        pairids = {p["id"] for p in group}
        full = [(newfull if i in newfull else oldfull)[i] for i in sorted(ids)]
        matched = [r for r in oldmatched + newmatched if r["pair_id"] in pairids]
        require(len(full) == len(matched) == 2 * len(group), "test linkage")
        n = len(ids)
        agg = dict(
            full=summary(full, ["p_ai"]),
            matched=summary(matched, ["p_ai"]),
            native=dict(
                documents=n,
                verified=sum(native[k]["verified"] for k in ids),
                label_correct=sum(bool(native[k]["label_correct"]) for k in ids),
            ),
            decisions=dict(
                historical_fp=sum(not r["y"] and r["p_ai"] >= 0.5 for r in full),
                ai_fn=sum(bool(r["y"] and r["p_ai"] < 0.5) for r in full),
            ),
            units_by_language={},
        )
        for lang in ("zh", "en"):
            subset = [r for r in full if r["lang"] == lang]
            if subset:
                agg["units_by_language"][lang] = dict(
                    ai_median=statistics.median(docs[r["id"]]["units"] for r in subset if r["y"]),
                    human_median=statistics.median(docs[r["id"]]["units"] for r in subset if not r["y"]),
                )
        metrics[name] = agg
    save(
        SUP / "metrics.json",
        dict(
            metrics=metrics,
            plan_sha256=hash_file(PLAN),
            receipts_sha256=hash_file(RECEIPTS),
            calibration_sha256=hash_file(CALIBRATION),
            documents=len(pooled),
            pairs=len(allpairs),
            repeat_human_max_delta=max(repeated),
            repeat_human_mean_delta=statistics.mean(repeated),
            duplicate_historical_ids=len(repeated),
        ),
    )
    print("additional", dump(metrics["additional"]["full"]["methods"]["p_ai"]))
    print("combined", dump(metrics["all"]["full"]["methods"]["p_ai"]))


if __name__ == "__main__":
    run()
