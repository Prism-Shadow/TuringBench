"""Freeze audit jobs, preserve all attempts and replay reports without model calls."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import audit_api, essay_audit
from .essay_discriminator import frozen, immutable, stamp
from .io import Invalid, digest, fields, read, sha256

ROOT = Path(__file__).resolve().parents[2]


def code_files():
    return sorted((ROOT / "src/turingbench").glob("*.py")) + [ROOT / "scripts" / name for name in
        ("essay_audit.py", "audit_calibration.py", "audit_triage.py", "audit-calibration.template.html")]


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in code_files()}


def validate_dataset(dataset):
    fields(dataset, {"schema", "purpose", "cases"})
    if dataset["schema"] != "essay-audit-dataset/1" or dataset["purpose"] not in ("development", "calibration_pilot"):
        raise Invalid("Use a versioned development/calibration dataset")
    if not isinstance(dataset["cases"], list) or not dataset["cases"]:
        raise Invalid("Dataset has no cases")
    seen, splits = set(), {}
    for case in dataset["cases"]:
        fields(case, {"id", "source_group", "split", "task", "expectation"})
        ident = case["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", ident) or ident in seen:
            raise Invalid("Case IDs must be safe and unique")
        seen.add(ident)
        group = essay_audit.nonempty(case["source_group"])
        if case["split"] not in ("train", "validation"):
            raise Invalid("Development runner must not access final test items")
        if group in splits and splits[group] != case["split"]:
            raise Invalid("Source groups cannot cross train/validation")
        splits[group] = case["split"]
        essay_audit.context(case["task"])
        if case["expectation"] is not None:
            fields(case["expectation"], {"origin", "status"})
            if (case["expectation"]["origin"] != "engineering_control" or
                    case["expectation"]["status"] not in ("pass", "defect", "uncertain") or
                    case["task"]["mode"] not in ("quality", "brief", "fidelity")):
                raise Invalid("Only engineering expectations supported here; use genuine review intake for human labels")


def prepare(dataset, folder, profiles, variants=("adapted",), *, max_calls=20, max_tokens=4096,
            strict_json=False, root=ROOT):
    folder = Path(folder).resolve()
    if not any(folder.is_relative_to((Path(root) / name).resolve()) and folder != (Path(root) / name).resolve()
               for name in ("outputs", "private")):
        raise Invalid("Audit runs contain source text: use a new folder under outputs/ or private/")
    if folder.exists():
        raise Invalid("Output already exists; do not overwrite a frozen run")
    validate_dataset(dataset)
    if not isinstance(profiles, list) or not profiles:
        raise Invalid("Explicit profile list required")
    for profile in profiles:
        audit_api.validate_profile(profile)
    if len({p["id"] for p in profiles}) != len(profiles):
        raise Invalid("Distinct explicit profiles required")
    if not variants or len(set(variants)) != len(variants) or set(variants) - {"adapted", "q3"}:
        raise Invalid("Select unique supported prompt variants")
    if type(max_calls) is not int or not 1 <= max_calls <= 10000 or type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise Invalid("Explicit bounded calls and output tokens required")
    if type(strict_json) is not bool:
        raise Invalid("strict_json must be boolean")
    if strict_json and any(not p["strict_json"] for p in profiles):
        raise Invalid("Every selected profile must support strict JSON for this run")
    # A prompt/model factorial keeps transport constraints off. Test native schema
    # in a separate run so its effect is not mislabeled as a prompt improvement.
    if len(variants) > 1 and strict_json:
        raise Invalid("Prompt comparison must hold native schema constraints off")
    jobs = []
    for case in dataset["cases"]:
        for profile in profiles:
            for variant in variants:
                for swapped in ([False, True] if case["task"]["mode"] == "readability" else [False]):
                    task = deepcopy(case["task"])
                    if swapped:
                        task["text_A"], task["text_B"] = task["text_B"], task["text_A"]
                    jobs.append({"id": f"job-{len(jobs)+1:05d}", "case_id": case["id"],
                        "profile_id": profile["id"], "variant": variant, "swapped": swapped,
                        "task": task, "request": essay_audit.request(task, variant)})
    if len(jobs) > max_calls:
        raise Invalid(f"Planned {len(jobs)} calls exceeds the explicit {max_calls} call ceiling")
    plan = {"schema": "essay-audit-plan/1", "created_at": stamp(), "dataset_sha256": digest(dataset),
        "jobs_sha256": digest(jobs), "profiles": profiles, "variants": list(variants),
        "code_sha256": code_hashes(), "max_calls": max_calls, "planned_calls": len(jobs),
        "max_output_tokens_per_call": max_tokens, "max_output_tokens_total": len(jobs) * max_tokens,
        "native_strict_json": strict_json, "network_retries": 0, "stop_after_consecutive_failures": 3,
        "automatic_release_enabled": False, "human_calibrated": False}
    folder.mkdir(parents=True)
    immutable(folder / "dataset.json", dataset)
    immutable(folder / "jobs.json", jobs)
    immutable(folder / "plan.json", plan)
    for path in code_files():
        target = folder / "code" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    return plan


def verify_plan(folder):
    plan = frozen(folder / "plan.json")
    dataset = frozen(folder / "dataset.json", plan["dataset_sha256"])
    jobs = frozen(folder / "jobs.json", plan["jobs_sha256"])
    validate_dataset(dataset)
    if code_hashes() != plan["code_sha256"]:
        raise Invalid("Audit code changed after freeze; replay with the stored code snapshot")
    if len(jobs) != plan["planned_calls"] or len(jobs) > plan["max_calls"]:
        raise Invalid("Frozen call budget mismatch")
    cases = {c["id"]: c for c in dataset["cases"]}
    for job in jobs:
        task = deepcopy(cases[job["case_id"]]["task"])
        if job["swapped"]:
            task["text_A"], task["text_B"] = task["text_B"], task["text_A"]
        if task != job["task"] or essay_audit.request(task, job["variant"]) != job["request"]:
            raise Invalid("Frozen job no longer matches the data and prompt")
    return plan, dataset, jobs


def interpret(trace, job):
    if trace["status"] != "received":
        return {"status": "transport_failure"}
    if trace["receipt"].get("stop_reason") not in ("stop", "end_turn", "completed"):
        return {"status": "incomplete_or_refused"}
    try:
        return {"status": "valid", "prediction": essay_audit.prediction(trace["raw"], job["task"], job["variant"])}
    except Invalid as exc:
        return {"status": "protocol_failure", "reason": str(exc)}


def run(folder):
    folder = Path(folder)
    plan, dataset, jobs = verify_plan(folder)
    profiles = {p["id"]: p for p in plan["profiles"]}
    missing = [p["id"] for p in profiles.values() if not os.environ.get(p["key_env"])]
    if missing:
        raise Invalid("Missing configured credentials for profiles: " + ", ".join(missing))
    if (folder / "started.json").exists():
        raise Invalid("Run already started; no selective retries or overwrites")
    immutable(folder / "started.json", {"plan_sha256": digest(plan), "at": stamp()})
    failures, attempted = 0, 0
    for job in jobs:
        immutable(folder / "requests" / (job["id"] + ".json"), job)
        profile = {**profiles[job["profile_id"]], "strict_json": plan["native_strict_json"]}
        attempted += 1
        try:
            raw, receipt = audit_api.complete(profile, job["request"], plan["max_output_tokens_per_call"])
            trace = {"status": "received", "raw": raw, "receipt": receipt}
        except Invalid as exc:
            trace = {"status": "failed", "reason": str(exc)}
        trace["job_sha256"] = digest(job)
        immutable(folder / "traces" / (job["id"] + ".json"), trace)
        result = interpret(trace, job)
        immutable(folder / "results" / (job["id"] + ".json"), result)
        failures = failures + 1 if result["status"] != "valid" else 0
        if failures >= plan["stop_after_consecutive_failures"]:
            break
    immutable(folder / "finished.json", {"at": stamp(), "attempted": attempted,
        "stopped_early": attempted < len(jobs)})
    return report(folder)


def report(folder):
    folder = Path(folder)
    plan, dataset, jobs = verify_plan(folder)
    cases = {c["id"]: c for c in dataset["cases"]}
    if (folder / "started.json").exists() and frozen(folder / "started.json")["plan_sha256"] != digest(plan):
        raise Invalid("Run start does not match frozen plan")
    planned_ids = {j["id"] for j in jobs}
    for name in ("requests", "traces", "results"):
        if any(p.stem not in planned_ids for p in (folder / name).glob("*.json")):
            raise Invalid("Unplanned audit artifact")
    buckets, readable = {}, defaultdict(list)
    response_models, usages = set(), []
    for job in jobs:
        key = "/".join((job["profile_id"], job["variant"], job["task"]["mode"]))
        bucket = buckets.setdefault(key, {"planned": 0, "attempted": 0, "valid": 0,
            "statuses": Counter(), "case_ids": set(), "source_groups": set(),
            "engineering_expected": 0, "engineering_matched": 0})
        case = cases[job["case_id"]]
        bucket["planned"] += 1
        bucket["case_ids"].add(case["id"])
        bucket["source_groups"].add(case["source_group"])
        if case["expectation"]:
            bucket["engineering_expected"] += 1
        req_path = folder / "requests" / (job["id"] + ".json")
        trace_path = folder / "traces" / (job["id"] + ".json")
        result_path = folder / "results" / (job["id"] + ".json")
        if not req_path.exists():
            if trace_path.exists() or result_path.exists():
                raise Invalid("Trace/result without attempted request")
            bucket["statuses"]["not_run"] += 1
            continue
        bucket["attempted"] += 1
        if not (folder / "started.json").exists():
            raise Invalid("Attempted requests require a frozen start record")
        if frozen(req_path) != job:
            raise Invalid("Attempt does not match the planned request")
        if not trace_path.exists():
            if result_path.exists():
                raise Invalid("Result without trace")
            bucket["statuses"]["unrecorded_attempt"] += 1
            continue
        trace = frozen(trace_path)
        if trace["job_sha256"] != digest(job):
            raise Invalid("Trace does not match job")
        if trace["status"] == "received":
            receipt = trace["receipt"]
            profile = next(p for p in plan["profiles"] if p["id"] == job["profile_id"])
            if (receipt["prompt_sha256"] != digest({k: job["request"][k] for k in ("system", "prompt")})
                    or receipt["requested_model"] != profile["model"]
                    or receipt["max_tokens"] != plan["max_output_tokens_per_call"]
                    or receipt["provider_host"] != urlsplit(profile["base_url"]).hostname
                    or receipt["protocol"] != profile.get("wire_protocol", profile["protocol"])):
                raise Invalid("Receipt does not match the frozen input/model/budget")
            if profile["protocol"] != "legacy":
                _, body = audit_api.body_for({**profile, "strict_json": plan["native_strict_json"]},
                    job["request"], plan["max_output_tokens_per_call"])
                if receipt["body_sha256"] != digest(body):
                    raise Invalid("Receipt body does not match the frozen schema and reasoning parameters")
            response_models.add(str(receipt.get("response_model")))
            usages.append(receipt.get("usage", {}))
        result = interpret(trace, job)
        if result_path.exists() and frozen(result_path) != result:
            raise Invalid("Stored result differs from replayed trace")
        if result["status"] == "valid":
            bucket["valid"] += 1
            pred = result["prediction"]
            bucket["statuses"][pred["status"]] += 1
            if case["expectation"] and pred["status"] == case["expectation"]["status"]:
                bucket["engineering_matched"] += 1
            if job["task"]["mode"] == "readability":
                scores = {k: None if v is None else -v if job["swapped"] else v for k, v in pred["scores"].items()}
                readable[(job["profile_id"], case["id"])].append(scores)
        else:
            bucket["statuses"][result["status"]] += 1
    for bucket in buckets.values():
        bucket["statuses"] = dict(bucket["statuses"])
        bucket["cases"] = len(bucket.pop("case_ids"))
        bucket["source_groups"] = len(bucket["source_groups"])
    attempted = sum(b["attempted"] for b in buckets.values())
    if (folder / "finished.json").exists() and frozen(folder / "finished.json")["attempted"] != attempted:
        raise Invalid("Finished count differs from attempted requests")
    readable_planned = {(j["profile_id"], j["case_id"]) for j in jobs if j["task"]["mode"] == "readability"}
    both_valid = [s for s in readable.values() if len(s) == 2 and all(v is not None for p in s for v in p.values())]
    return {"schema": "essay-audit-report/1", "plan_sha256": digest(plan), "purpose": dataset["purpose"],
        "planned_calls": len(jobs), "attempted_calls": attempted,
        "valid_calls": sum(b["valid"] for b in buckets.values()), "by_configuration": buckets,
        "readability_order_check": {"planned_pairs": len(readable_planned), "both_valid": len(both_valid),
                                     "exactly_consistent": sum(s[0] == s[1] for s in both_valid)},
        "response_models": sorted(response_models), "usage": usages,
        "human_calibrated": False, "automatic_release_enabled": False,
        "note": "Engineering controls and model opinions only; no human accuracy, source certification or RSI claim."}
