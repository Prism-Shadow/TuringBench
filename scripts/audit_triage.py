"""Offline Q triage. Only the anonymous input and verified model outputs decide priority."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
POLICY = "essay-q-priority-pilot/1"
SAMPLE_SEED = "turingbench-q-triage-001"
SAMPLE_DENOMINATOR = 5


def priority(text, results, *, rules=()):
    """Expects the result of audit_batch.interpret for every planned adapted Q job."""
    reasons = set()
    if re.search(r"</parameter>\s*$", text):
        reasons.add("trailing_tag")
    required = {r["id"]: r["required"] for r in rules}
    statuses = set()
    if not results:
        reasons.add("missing_judge")
    for result in results:
        if result["status"] != "valid":
            reasons.add("failed_or_missing")
            continue
        pred = result["prediction"]
        statuses.add(pred["status"])
        if pred["status"] not in ("pass", "defect"):
            reasons.add("uncertain")
        minor_omissions = set()
        for issue in pred["issues"]:
            if issue["severity"] in ("major", "critical"):
                reasons.add("substantial_issue")
            elif issue["severity"] == "uncertain":
                reasons.add("uncertain")
            elif issue["kind"] == "omission" and issue["severity"] == "minor":
                minor_omissions.update(issue["source_ids"])
        for row in pred["materials"]:
            status, key = row["status"], row["id"]
            if status in ("contradicted", "uncertain"):
                reasons.add(status)
            if required.get(key, True):
                if status == "missing":
                    reasons.add("missing_material")
                if status == "partial" and key not in minor_omissions:
                    reasons.add("ungraded_partial")
        if any(d["status"] != "pass" for d in pred["dimensions"].values()):
            reasons.add("dimension_issue")
        if pred["status"] == "defect" and not any(i["severity"] == "minor" for i in pred["issues"]):
            if not reasons:
                reasons.add("ungraded_defect")
    if len(statuses) > 1:
        reasons.add("judge_disagreement")
    category = "priority" if reasons else "advice" if statuses == {"defect"} else "pass_candidate"
    return {"category": category, "reasons": sorted(reasons)}


def build_queue(entries):
    """Order-independent one-in-five sample per non-priority pool, rounded up."""
    queue = {}
    for key, task, results in entries:
        if task["mode"] != "quality" or key in queue:
            raise ValueError("Triage requires distinct anonymous Q cases")
        decision = priority(task["text"], results, rules=task["conditions"].get("material_rules", []))
        queue[key] = {**decision, "sampled": False, "review": decision["category"] == "priority"}
    if not queue:
        raise ValueError("Empty triage input")
    for group in ("pass_candidate", "advice"):
        keys = [k for k, v in queue.items() if v["category"] == group]
        keys.sort(key=lambda k: hashlib.sha256(f"{SAMPLE_SEED}/{group}/{k}".encode()).digest())
        for key in keys[::SAMPLE_DENOMINATOR]:
            queue[key].update(sampled=True, review=True)
    return {"policy": POLICY, "sample_seed": SAMPLE_SEED, "sample_denominator": SAMPLE_DENOMINATOR,
            "stage": "retrospective_simulation", "automatic_release_enabled": False,
            "total": len(queue), "category_counts": dict(Counter(x["category"] for x in queue.values())),
            "sampled": sum(x["sampled"] for x in queue.values()),
            "review": sum(x["review"] for x in queue.values()), "queue": queue}


def replay(folder):
    from turingbench import audit_batch as batch
    from turingbench.essay_discriminator import frozen
    checked = batch.report(folder)
    _, dataset, jobs = batch.verify_plan(folder)
    results = {case["id"]: [] for case in dataset["cases"]}
    for job in jobs:
        if job["task"]["mode"] != "quality" or job["variant"] != "adapted":
            raise ValueError("Use a dedicated adapted Q batch")
        path = folder / "traces" / (job["id"] + ".json")
        result = batch.interpret(frozen(path), job) if path.is_file() else {"status": "not_run"}
        results[job["case_id"]].append(result)
    view = build_queue((c["id"], c["task"], results[c["id"]]) for c in dataset["cases"])
    return {**view, "plan_sha256": checked["plan_sha256"]}


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from turingbench.audit_calibration import private_path
    from turingbench.essay_discriminator import immutable
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = replay(private_path(args.run))
        immutable(private_path(args.output), result)
        print(json.dumps({k: v for k, v in result.items() if k != "queue"}, ensure_ascii=False))
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")
