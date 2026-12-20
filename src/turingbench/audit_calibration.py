"""Independent human calibration intake. Pilot evidence never enables release."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import re
import unicodedata

from . import audit_batch, essay_audit
from .essay_discriminator import frozen, immutable, stamp
from .io import Invalid, digest, fields, read, sha256

ROOT = Path(__file__).resolve().parents[2]
AXES = ("coverage", "factuality", "expression")
POLICY = {
    "schema": "essay-audit-calibration-policy/1",
    "scope": "Chinese essay Q; fidelity requires its own real paired calibration",
    "stage": "development_pilot", "initial_annotation_target": 100,
    "confidence": .95, "maximum_approved_serious_error_rate": .01,
    "maximum_serious_defect_escape_rate": .01, "maximum_normal_false_alarm_rate": .05,
    "minimum_automation_coverage": .70, "minimum_human_time_saving": .50,
    "routing": "All configured judges valid and pass; otherwise human review",
    "independent_unit": "author/source group; repeated variants are correlated",
    "primary_test": "New authors and works; fixed size and policy before labels; no optional stopping",
    "time_saving": "Separate randomized or counterbalanced baseline-vs-assisted timing study",
    "confidence_scope": "Each safety bound is one-sided 95%; no joint 95% claim",
    "automatic_release_enabled": False,
}


def private_path(path, root=ROOT):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not any(path.is_relative_to(root / name) and path != root / name for name in ("private", "outputs")):
        raise Invalid("Calibration text and votes must stay under private/ or outputs/")
    return path


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value):
        raise Invalid("Use a short alphanumeric ID")
    return value


def reviewer_key(value):
    value = unicodedata.normalize("NFKC", essay_audit.nonempty(value)).strip().casefold()
    if len(value) > 100:
        raise Invalid("Reviewer ID is too long")
    return digest(value)


def prepare(dataset, folder, provenance=None, *, root=ROOT):
    folder = private_path(folder, root)
    if folder.exists():
        raise Invalid("Use a new calibration directory")
    audit_batch.validate_dataset(dataset)
    if dataset["purpose"] != "calibration_pilot":
        raise Invalid("This intake is for a calibration pilot, not a final certification test")
    if any(c["expectation"] is not None or c["task"]["mode"] not in ("quality", "fidelity") for c in dataset["cases"]):
        raise Invalid("Human packets require unlabelled Q/fidelity tasks, no engineering answers")
    package = {"schema": "essay-audit-calibration/1", "created_at": stamp(),
               "dataset": deepcopy(dataset), "policy": deepcopy(POLICY), "provenance": provenance or {},
               "human_labels_created": 0, "automatic_release_enabled": False}
    folder.mkdir(parents=True)
    immutable(folder / "package.json", package)
    for slot in ("reviewer-a", "reviewer-b"):
        make_packet(folder, slot, root=root)
    return report(folder)


def opened(folder):
    package = frozen(Path(folder) / "package.json")
    if package["schema"] != "essay-audit-calibration/1" or package["policy"] != POLICY:
        raise Invalid("Unknown or changed frozen calibration policy")
    audit_batch.validate_dataset(package["dataset"])
    return package


def packet_item(case, slot, package):
    anon = "item-" + digest({"case": case["id"], "package": digest(package), "slot": slot})[:12]
    left, right = essay_audit.context(case["task"])
    task = case["task"]
    return {"id": anon, "mode": task["mode"], "genre": task.get("genre", "散文"),
            "conditions": task.get("conditions"), "source": list(left.values()), "target": list(right.values())}


def make_packet(folder, slot, *, root=ROOT):
    folder = private_path(folder, root)
    if slot not in ("reviewer-a", "reviewer-b", "adjudicator"):
        raise Invalid("Unknown reviewer slot")
    package = opened(folder)
    selected = package["dataset"]["cases"]
    if slot == "adjudicator":
        labels, state = gold(folder)
        selected = [c for c in selected if c["id"] in state["adjudication_needed"]]
        if not selected:
            raise Invalid("No independently double-reviewed disputes to adjudicate yet")
    order = list(selected)
    random.Random(digest({"package": digest(package), "slot": slot})).shuffle(order)
    items, mapping = [], {}
    for case in order:
        # Never include author, generator, expected label, Q output or other votes.
        item = packet_item(case, slot, package)
        mapping[item["id"]] = case["id"]
        items.append(item)
    packet = {"schema": "essay-audit-human-packet/1", "package_sha256": digest(package),
              "slot": slot, "items": items}
    immutable(folder / f"{slot}.packet.json", packet)
    immutable(folder / f"{slot}.mapping.json", mapping)
    template = (ROOT / "scripts/audit-calibration.template.html").read_text(encoding="utf-8")
    payload = json.dumps({"packet": packet, "packet_sha256": digest(packet)}, ensure_ascii=False)
    page = template.replace("__PAYLOAD__", payload.replace("<", "\\u003c"))
    with (folder / f"{slot}.html").open("x", encoding="utf-8") as stream:
        stream.write(page)
    return {"slot": slot, "items": len(items), "packet_sha256": digest(packet)}


def validate_answer(answer, task):
    fields(answer, {"axes", "severity", "findings"})
    fields(answer["axes"], set(AXES))
    values = list(answer["axes"].values())
    if any(v not in ("pass", "fail", "uncertain") for v in values):
        raise Invalid("Every axis needs a real human choice")
    status = "defect" if "fail" in values else "uncertain" if "uncertain" in values else "pass"
    allowed = {"pass": ("none",), "defect": ("minor", "major", "critical"), "uncertain": ("uncertain",)}
    if answer["severity"] not in allowed[status]:
        raise Invalid("Severity does not match the selected axes")
    if not isinstance(answer["findings"], list):
        raise Invalid("Expected human evidence findings")
    left, right = essay_audit.context(task)
    findings = []
    for item in answer["findings"]:
        fields(item, {"axis", "source_ids", "target_ids", "note"})
        if item["axis"] not in AXES or answer["axes"][item["axis"]] == "pass":
            raise Invalid("A finding must support a fail/uncertain axis")
        essay_audit.nonempty(item["note"])
        for key in ("source_ids", "target_ids"):
            if not isinstance(item[key], list) or any(not isinstance(i, str) for i in item[key]):
                raise Invalid("Evidence IDs must be lists of strings")
        if not item["source_ids"] and not item["target_ids"]:
            raise Invalid("Findings need a material or sentence anchor")
        findings.append({**item, "source_quotes": essay_audit.locate(item["source_ids"], left),
                         "target_quotes": essay_audit.locate(item["target_ids"], right)})
    if any(v != "pass" and not any(f["axis"] == axis for f in findings) for axis, v in answer["axes"].items()):
        raise Invalid("Each fail/uncertain axis needs evidence")
    return {"status": status, **answer, "findings": findings}


def validate_review(folder, review):
    fields(review, {"schema", "packet_sha256", "slot", "reviewer_id", "status",
                    "independent", "unassisted", "seen_model_verdicts", "answers"})
    if review["schema"] != "essay-audit-human-review/1" or review["status"] != "final":
        raise Invalid("Only an actually submitted final review can be imported")
    slot = safe_id(review["slot"])
    if slot not in ("reviewer-a", "reviewer-b", "adjudicator"):
        raise Invalid("Unknown reviewer slot")
    packet = frozen(Path(folder) / f"{slot}.packet.json", review["packet_sha256"])
    package = opened(folder)
    if packet["package_sha256"] != digest(package) or packet["slot"] != slot:
        raise Invalid("Review packet belongs to a different package")
    for name in ("independent", "unassisted", "seen_model_verdicts"):
        if type(review[name]) is not bool:
            raise Invalid("Review independence questions must be explicitly answered")
    mapping = frozen(Path(folder) / f"{slot}.mapping.json")
    cases = {c["id"]: c for c in package["dataset"]["cases"]}
    if set(mapping) != {i["id"] for i in packet["items"]}:
        raise Invalid("Review mapping differs from packet")
    if len(set(mapping.values())) != len(mapping):
        raise Invalid("Review mapping duplicates a case")
    for item in packet["items"]:
        ident = mapping[item["id"]]
        if ident not in cases or packet_item(cases[ident], slot, package) != item:
            raise Invalid("Review mapping no longer matches the reviewed task")
    if not isinstance(review["answers"], dict) or not review["answers"] or set(review["answers"]) - set(mapping):
        raise Invalid("Require at least one answer to a known item; unanswered items stay missing")
    answers = {mapping[key]: validate_answer(answer, cases[mapping[key]]["task"])
               for key, answer in review["answers"].items()}
    return {"slot": slot, "reviewer_key": reviewer_key(review["reviewer_id"]), "answers": answers,
            "eligible": review["independent"] and review["unassisted"] and not review["seen_model_verdicts"]}


def submissions(folder):
    result = {}
    for path in sorted((Path(folder) / "intake").glob("*/receipt.json")):
        receipt = frozen(path)
        raw = path.parent / "original.json"
        if sha256(raw) != receipt["original_sha256"]:
            raise Invalid("A human original has changed")
        parsed = validate_review(folder, read(raw))
        if parsed != receipt["validated"] or receipt["original_sha256"] in result:
            raise Invalid("Human receipt cannot be replayed uniquely")
        result[receipt["original_sha256"]] = receipt
    superseded = set()
    for key, rec in result.items():
        parent = rec["supersedes"]
        if parent is not None:
            if parent not in result or parent == key or parent in superseded:
                raise Invalid("Invalid or branching review correction")
            prior = result[parent]["validated"]
            if any(prior[k] != rec["validated"][k] for k in ("slot", "reviewer_key")):
                raise Invalid("A correction must belong to the same person and slot")
            superseded.add(parent)
    active = [rec for key, rec in result.items() if key not in superseded]
    keys = [r["validated"]["reviewer_key"] for r in active]
    slots = [r["validated"]["slot"] for r in active]
    if len(set(keys)) != len(keys) or len(set(slots)) != len(slots) or (result and not active):
        raise Invalid("Each reviewer and slot must have one current submission; aliases are not new people")
    return result, active


def receive(folder, source, *, supersedes=None, root=ROOT):
    folder = private_path(folder, root)
    source = Path(source)
    parsed, original_hash = validate_review(folder, read(source)), sha256(source)
    all_submissions, active = submissions(folder)
    if original_hash in all_submissions:
        return {"duplicate": True, "new_reviewers": 0, "receipt_sha256": original_hash}
    matching = [r for r in active if r["validated"]["slot"] == parsed["slot"] or
                r["validated"]["reviewer_key"] == parsed["reviewer_key"]]
    if matching:
        if (len(matching) != 1 or supersedes != matching[0]["original_sha256"] or
                any(matching[0]["validated"][k] != parsed[k] for k in ("slot", "reviewer_key"))):
            raise Invalid("Same reviewer/slot needs an explicit correction of its current receipt")
    elif supersedes is not None:
        raise Invalid("Correction does not name this reviewer's current receipt")
    dest = folder / "intake" / original_hash
    dest.mkdir(parents=True)
    (dest / "original.json").write_bytes(source.read_bytes())
    immutable(dest / "receipt.json", {"original_sha256": original_hash, "supersedes": supersedes,
                                       "received_at": stamp(), "validated": parsed})
    return {"duplicate": False, "new_reviewers": int(not matching), "eligible": parsed["eligible"],
            "receipt_sha256": original_hash, "answered": len(parsed["answers"])}


def flag_adjudication(folder, receipt_sha256, reason, *, root=ROOT):
    """Suspend one disputed receipt in the working view, preserving votes and frozen replay."""
    folder = private_path(folder, root)
    package = opened(folder)
    _, current = submissions(folder)
    match = next((r for r in current if r["original_sha256"] == receipt_sha256
                  and r["validated"]["slot"] == "adjudicator"), None)
    if not match:
        raise Invalid("Expected the current adjudicator's exact receipt")
    note = {"schema": "essay-adjudication-dispute/1", "package_sha256": digest(package),
            "original_sha256": receipt_sha256, "reason": essay_audit.nonempty(reason),
            "status": "pending_clarification", "scope": "this_receipt_only"}
    path = folder / "review-notices" / (receipt_sha256 + ".json")
    if path.exists():
        if frozen(path) != note:
            raise Invalid("A different notice already exists for this receipt")
    else:
        immutable(path, note)
    return {"notice_sha256": digest(note), "held_answers": len(match["validated"]["answers"])}


def adjudication_holds(folder, package, history):
    held = set()
    for path in (Path(folder) / "review-notices").glob("*.json"):
        note = frozen(path)
        fields(note, {"schema", "package_sha256", "original_sha256", "reason", "status", "scope"})
        if (note["schema"] != "essay-adjudication-dispute/1" or note["package_sha256"] != digest(package)
                or note["status"] != "pending_clarification" or note["scope"] != "this_receipt_only"
                or note["original_sha256"] != path.stem or path.stem not in history
                or history[path.stem]["validated"]["slot"] != "adjudicator"):
            raise Invalid("Invalid adjudication dispute binding")
        essay_audit.nonempty(note["reason"])
        held.add(path.stem)
    return held


def gold(folder):
    package = opened(folder)
    history, current = submissions(folder)
    held = adjudication_holds(folder, package, history)
    eligible = {r["validated"]["slot"]: r["validated"] for r in current
                if r["validated"]["eligible"] and r["original_sha256"] not in held}
    labels, disagreements, agreements, paired = {}, [], 0, 0
    for case in package["dataset"]["cases"]:
        ident = case["id"]
        pair = [eligible.get(s, {}).get("answers", {}).get(ident) for s in ("reviewer-a", "reviewer-b")]
        if not all(pair):
            continue
        paired += 1
        equal = all(pair[0][key] == pair[1][key] for key in ("axes", "severity"))
        agreements += equal
        if equal and pair[0]["status"] != "uncertain" and "uncertain" not in pair[0]["axes"].values():
            labels[ident] = {**pair[0], "method": "independent_pair_agreement"}
        else:
            disagreements.append(ident)
            third = eligible.get("adjudicator", {}).get("answers", {}).get(ident)
            if third and third["status"] != "uncertain" and "uncertain" not in third["axes"].values():
                labels[ident] = {**third, "method": "third_human_adjudication"}
    return labels, {"submissions_including_corrections": len(history), "current_reviewers": len(current),
                    "held_adjudications": sum(r["original_sha256"] in held for r in current),
                    "eligible_reviewers": len(eligible), "independence": "self_attested_not_identity_verified",
                    "double_reviewed": paired, "exact_axis_and_severity_agreements": agreements,
                    "adjudication_needed": [i for i in disagreements if i not in labels],
                    "unresolved_cases": len(package["dataset"]["cases"]) - len(labels)}


def binomial_upper(errors, total, confidence=.95):
    """One-sided Clopper-Pearson upper bound; fixed independent sample only."""
    if type(errors) is not int or type(total) is not int or not 0 <= errors <= total or not 0 < confidence < 1:
        raise Invalid("Invalid binomial counts/confidence")
    if total == 0:
        return None
    if errors == total:
        return 1.0
    if errors == 0:
        return -math.expm1(math.log1p(-confidence) / total)
    def cdf(p):
        logs = [math.lgamma(total+1)-math.lgamma(i+1)-math.lgamma(total-i+1)
                + i*math.log(p)+(total-i)*math.log1p(-p) for i in range(errors+1)]
        maximum = max(logs)
        return math.exp(maximum) * sum(math.exp(x-maximum) for x in logs)
    lo, hi = errors / total, 1.0
    for _ in range(70):
        mid = (lo+hi)/2
        if mid >= 1:
            break
        if cdf(mid) > 1-confidence:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def routes_from_run(folder, run):
    """Replay actual frozen jobs; do not accept a user-written list of passes."""
    package = opened(folder)
    audit_batch.report(run)
    plan, dataset, jobs = audit_batch.verify_plan(Path(run))
    if digest(dataset) != digest(package["dataset"]):
        raise Invalid("Model run and human package must use identical tasks and conditions")
    grouped = {c["id"]: [] for c in dataset["cases"]}
    for job in jobs:
        trace = Path(run) / "traces" / (job["id"] + ".json")
        result = audit_batch.interpret(frozen(trace), job) if trace.exists() else {"status": "not_run"}
        grouped[job["case_id"]].append(result)
    routes = {}
    for ident, values in grouped.items():
        valid = [v["prediction"]["status"] for v in values if v["status"] == "valid"]
        routes[ident] = {"auto_candidate": bool(values) and len(valid) == len(values) and all(s == "pass" for s in valid),
                         "defect_flag": "defect" in valid,
                         "failed_or_missing": any(v["status"] != "valid" for v in values)}
    return routes, digest(plan)


def report(folder, run=None):
    package = opened(folder)
    labels, review = gold(folder)
    cases = package["dataset"]["cases"]
    groups = {c["id"]: c["source_group"] for c in cases}
    routes, plan_hash = routes_from_run(folder, run) if run is not None else ({}, None)
    proposed = [i for i, r in routes.items() if r["auto_candidate"]]
    serious = [i for i, v in labels.items() if v["severity"] in ("major", "critical")]
    normal = [i for i, v in labels.items() if v["status"] == "pass"]
    def metric(denominator, numerator):
        independent = len({groups[i] for i in denominator}) == len(denominator)
        fully_labelled = all(i in labels for i in denominator)
        bound = binomial_upper(len(numerator), len(denominator)) if independent and fully_labelled else None
        return {"errors": len(numerator), "total": len(denominator), "labelled": sum(i in labels for i in denominator),
                "rate": len(numerator)/len(denominator) if denominator and fully_labelled else None,
                "one_sided_95_upper": bound,
                "bound_applicability": "pilot_descriptive_only" if bound is not None else
                    "missing_labels_or_correlated_groups_or_empty_denominator"}
    metrics = {
        "serious_errors_among_auto_candidates": metric(proposed, [i for i in proposed if i in serious]),
        "serious_defect_escape": metric(serious, [i for i in serious if i in proposed]) if routes else None,
        "normal_false_alarm": metric(normal, [i for i in normal if routes.get(i, {}).get("defect_flag")]) if routes else None,
        "automation_coverage": len(proposed)/len(cases) if routes else None,
        "failed_or_missing_cases": sum(r["failed_or_missing"] for r in routes.values()) if routes else len(cases),
        "human_time_saving": None,
    }
    def maximum(value, limit):
        return {"value": value, "limit": limit, "status": "pending" if value is None else
                "met_in_pilot_only" if value <= limit else "not_met"}
    approved_bound = metrics["serious_errors_among_auto_candidates"]["one_sided_95_upper"]
    escape_bound = (metrics["serious_defect_escape"] or {}).get("one_sided_95_upper")
    false_alarm = (metrics["normal_false_alarm"] or {}).get("rate")
    gates = {
        "approved_serious_error_bound": maximum(approved_bound, POLICY["maximum_approved_serious_error_rate"]),
        "serious_defect_escape_bound": maximum(escape_bound, POLICY["maximum_serious_defect_escape_rate"]),
        "normal_false_alarm_point_rate": maximum(false_alarm, POLICY["maximum_normal_false_alarm_rate"]),
        "automation_coverage": {"value": metrics["automation_coverage"], "minimum": POLICY["minimum_automation_coverage"],
            "status": "pending" if not routes else "met_in_pilot_only" if metrics["automation_coverage"] >= POLICY["minimum_automation_coverage"] else "not_met"},
        "human_time_saving": {"value": None, "minimum": POLICY["minimum_human_time_saving"], "status": "pending"},
        "held_out_test": {"status": "pending", "reason": "This package is explicitly development data"},
        "complete_independent_labels": {"status": "met_in_pilot_only" if len(labels) == len(cases) else "pending"},
    }
    comparisons_complete = len(labels) == len(cases) and metrics["failed_or_missing_cases"] == 0
    remaining = []
    if len(labels) < len(cases):
        remaining.append("Independent human votes and adjudication for unresolved cases")
    if not serious:
        remaining.append("Collect human-confirmed serious defects to estimate the escape rate")
    remaining.extend(["Representative 100-200 case calibration; current variants are correlated",
                      "Freeze routing and new-author final test before seeing outcomes",
                      "Meet both serious-error bounds in their own denominators",
                      "Measure comparable baseline and assisted human time", "Run shadow review and ongoing random audits"])
    return {"schema": "essay-audit-calibration-report/1", "package_sha256": digest(package),
            "model_plan_sha256": plan_hash, "stage": "development_pilot", "planned_cases": len(cases),
            "source_groups": len(set(groups.values())), "human_review": review,
            "resolved_human_labels": len(labels), "gold_statuses": dict(Counter(v["status"] for v in labels.values())),
            "metrics": metrics, "gate_checks": gates, "acceptance_claim": "not_established", "automatic_release_enabled": False,
            "case_comparisons_complete": comparisons_complete,
            "metrics_complete": comparisons_complete and all(gates[k]["value"] is not None for k in
                ("approved_serious_error_bound", "serious_defect_escape_bound", "normal_false_alarm_point_rate",
                 "automation_coverage", "human_time_saving")),
            "remaining": remaining,
            "scope_note": "Content labels do not validate source D, human-likeness, readability, or factual truth of the source."}
