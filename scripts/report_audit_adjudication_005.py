"""Replay the completed 005 pilot and export a redacted summary and private comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "private/essay-audit-calibration-005"
PUBLIC = ROOT / "validation/essay-audit-calibration-005"
RUN = ROOT / "outputs/essay-audit-calibration-005-pilot-astra"
PLAN = "9445d0380ad83350f7cdeb9b814e805240b5cd436190ceae4fb793b87c7274db"
THIRD = "2d581e376a0eda9994d94138858524f997f47fb84bb633da9321fe0f8ce0ec38"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_snapshot():
    # Bind the replay to the actual model run before loading its archived Python files.
    plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))["data"]
    raw = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    check(hashlib.sha256(raw).hexdigest() == PLAN, "Unexpected 005 model plan")
    for name, expected in plan["code_sha256"].items():
        check(hashlib.sha256((RUN / "code" / name).read_bytes()).hexdigest() == expected,
              "Archived code differs from plan")
    sys.path.insert(0, str(RUN / "code/src"))
    from turingbench import audit_calibration, audit_batch, io
    check(Path(audit_calibration.__file__).resolve().is_relative_to(RUN / "code"),
          "Run this replay from a fresh Python process")
    return audit_calibration, audit_batch, io


def comparison(rows, field):
    counts = Counter((r[field], r["model"]["status"]) for r in rows)
    ok, fp = counts["pass", "pass"], counts["pass", "defect"]
    fn, tp = counts["defect", "pass"], counts["defect", "defect"]
    check(ok + fp + fn + tp == len(rows), "Unexpected unresolved or unscored item")
    return {"normal_pass": ok, "normal_flagged": fp, "problem_pass": fn, "problem_flagged": tp,
            "same_overall_decision": ok + tp, "total": len(rows),
            "normal_false_alarm_rate": fp / (fp + ok) if fp + ok else None}


def prior_observations(io, cases):
    # Link only identical conditions AND text. Targeted comments never add full-text votes.
    old = io.read(ROOT / "validation/essay-paired-004/content-human-001.json")
    bundle = io.read(ROOT / "private/essay-paired-004/content-review-001.bundle.json")
    check(io.digest(bundle) == old["bundle_sha256"], "Previous evidence bundle mismatch")
    index = {(io.digest(case["task"]["conditions"]), io.digest(case["task"]["text"])): k
             for k, case in cases.items()}
    by_id = {row["issue_id"]: row for row in old["rows"]}
    linked = {k: [] for k in cases}
    for draft in bundle["drafts"]:
        key = (io.digest(draft["conditions"]), io.digest(draft["text"]))
        for issue in draft["issues"]:
            decision = by_id[issue["id"]]
            check(key == (decision["conditions_sha256"], decision["text_sha256"]) and key in index,
                  "Prior observation belongs to another version")
            check(draft["text"][issue["start"]:issue["end"]] == issue["quote"], "Old quote mismatch")
            linked[index[key]].append({"quote": issue["quote"], "decision": decision["submitted_decision"]})
    check(sum(map(len, linked.values())) == len(by_id), "Missing targeted observation")
    return linked


def compile_report():
    c, batch, io = load_snapshot()
    pair = io.read(PUBLIC / "human-intake-002.json")
    package = c.opened(FOLDER)
    cases = {row["id"]: row for row in package["dataset"]["cases"]}
    check(io.digest(package) == pair["package_sha256"] and pair["model_plan_sha256"] == PLAN,
          "Mismatched earlier review and model run")
    report = c.report(FOLDER, RUN)
    check(report == io.read(FOLDER / "astra-calibration-after-adjudication-003.json"),
          "Archived result differs from the offline replay")
    labels, state = c.gold(FOLDER)
    _, current = c.submissions(FOLDER)
    records = {row["validated"]["slot"]: row for row in current}
    check(state["eligible_reviewers"] == 3 and not state["unresolved_cases"], "Incomplete calibration")
    for prev in pair["submissions"]:
        check(records[prev["slot"]]["original_sha256"] == prev["original_sha256"], "Earlier vote changed")
    check(records["adjudicator"]["original_sha256"] == THIRD, "Different adjudication submission")
    positions = {}
    for slot in records:
        packet = c.frozen(FOLDER / f"{slot}.packet.json")
        mapping = c.frozen(FOLDER / f"{slot}.mapping.json")
        positions[slot] = {mapping[it["id"]]: n for n, it in enumerate(packet["items"], 1)}
    check(io.digest(c.frozen(FOLDER / "adjudicator.packet.json")) == pair["adjudication"]["packet_sha256"],
          "Adjudication packet differs from pair stage")
    a, b, third = (records[s]["validated"]["answers"] for s in ("reviewer-a", "reviewer-b", "adjudicator"))
    old = io.read(FOLDER / "astra-calibration-after-pair-002.json")
    check(set(third) == set(old["human_review"]["adjudication_needed"]) == set(positions["adjudicator"]),
          "The third review must cover exactly the original disputes")
    _, _, jobs = batch.verify_plan(RUN)
    check(len(jobs) == len(cases) == len(set(job["case_id"] for job in jobs)) == 15, "Unexpected model jobs")
    prior = prior_observations(io, cases)
    rows = []
    for job in jobs:
        key = job["case_id"]
        raw = c.frozen(RUN / "traces" / (job["id"] + ".json"))
        parsed = batch.interpret(raw, job)
        check(parsed["status"] == "valid", "Incomplete prediction")
        votes = {s: row["validated"]["answers"][key] for s, row in records.items()
                 if key in row["validated"]["answers"]}
        method = labels[key]["method"]
        check((method == "third_human_adjudication") == (key in third), "Unexpected adjudication scope")
        # Alternative only for sensitivity. One uncertain vote is an abstention.
        tally = Counter(x["status"] for x in votes.values())
        majority = "defect" if tally["defect"] >= 2 else "pass" if tally["pass"] >= 2 else None
        check(majority is not None, "Sensitivity analysis requires two matching votes")
        task = cases[key]["task"]
        target = c.essay_audit.context(task)[1]
        vote_detail = {s: {"position": positions[s][key], **v} for s, v in votes.items()}
        rows.append({"number": len(rows)+1, "origin": package["provenance"]["lineage"][key]["origin"],
                     "group": cases[key]["source_group"], "method": method, "label": labels[key]["status"],
                     "severity": labels[key]["severity"], "votes": vote_detail, "majority": majority,
                     "both_flagged_c_pass": a[key]["status"] == b[key]["status"] == "defect"
                         and third.get(key, {}).get("status") == "pass",
                     "trailing_parameter_tag": task["text"].rstrip().endswith("</parameter>"),
                     "prior": prior[key], "model": parsed["prediction"],
                     "conditions": task["conditions"], "sentences": list(target.values())})
    matrix = comparison(rows, "label")
    check(matrix["normal_false_alarm_rate"] == report["metrics"]["normal_false_alarm"]["rate"],
          "Official false-alarm rate differs from the paired table")
    flags = [r for r in rows if r["model"]["status"] == "defect" and r["label"] == "pass"]
    severity_buckets = Counter()
    for row in flags:
        levels = {item["severity"] for item in row["model"]["issues"]} - {"none"}
        bucket = ("includes_major_or_critical" if levels & {"major", "critical"} else
                  "minor_only" if levels == {"minor"} else "other_or_uncertain")
        severity_buckets[bucket] += 1
    third_record = io.read(FOLDER / "intake" / THIRD / "original.json")
    summary = {"schema": "essay-audit-adjudicated-pilot/1", "stage": "development_pilot",
               "package_sha256": io.digest(package), "model_plan_sha256": PLAN,
               "pair_report_sha256": io.digest(pair), "third_original_sha256": THIRD,
               "third_packet_sha256": third_record["packet_sha256"],
               "third_declarations": {k: third_record[k] for k in ("independent","unassisted","seen_model_verdicts")},
               "reviewers": state["eligible_reviewers"], "independence": state["independence"],
               "current_article_reviews": sum(len(r["validated"]["answers"]) for r in current),
               "article_count": len(rows), "source_groups": report["source_groups"],
               "initial_pair_agreements": state["exact_axis_and_severity_agreements"],
               "adjudicated": len(third), "third_decisions": dict(Counter(x["status"] for x in third.values())),
               "unresolved": state["unresolved_cases"], "final_severity": dict(Counter(r["severity"] for r in rows)),
               "frozen_rule_matrix": matrix, "model_flag_severity_on_adjudicated_normal": dict(severity_buckets),
               "same_direction_pair_overruled": sum(r["both_flagged_c_pass"] for r in rows),
               "post_hoc_majority_sensitivity": {"applied_to_official_labels": False,
                   "rule": "Two matching overall votes; uncertain abstains. No severity inferred.",
                   "changed_labels": sum(r["majority"] != r["label"] for r in rows),
                   "matrix": comparison(rows, "majority")},
               "normal_by_frozen_rule_with_visible_trailing_tag": sum(r["trailing_parameter_tag"] for r in flags),
               "normal_by_frozen_rule_with_prior_targeted_deviation": sum(
                   r["label"] == "pass" and any(p["decision"] == "deviation" for p in r["prior"]) for r in rows),
               "model_pass_source_groups": len({r["group"] for r in rows if r["model"]["status"] == "pass"}),
               "metrics": report["metrics"], "gate_checks": report["gate_checks"],
               "new_model_calls": 0, "automatic_release_enabled": False, "human_replacement_validated": False}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the saved outputs without writing")
    args = parser.parse_args()
    summary, rows = compile_report()
    template = (ROOT / "scripts/audit-adjudication-005.template.html").read_text(encoding="utf-8")
    payload = json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False).replace("<", "\\u003c")
    outputs = {PUBLIC / "human-intake-003.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
               FOLDER / "coordinator-adjudication-003.html": template.replace("__PAYLOAD__", payload)}
    for path, text in outputs.items():
        if args.verify or path.exists():
            check(path.read_text(encoding="utf-8") == text, f"Different saved result: {path.name}")
    for path, text in outputs.items():
        if not args.verify and not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
    print(json.dumps({"verified": args.verify, "adjudicated": summary["adjudicated"],
                      "unresolved": summary["unresolved"], "matrix": summary["frozen_rule_matrix"]}))


if __name__ == "__main__":
    main()
