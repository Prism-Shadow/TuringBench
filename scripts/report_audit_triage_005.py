"""Recheck the A/B comparison and run a retrospective, model-only triage exercise."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import audit_triage
from report_audit_adjudication_005 import FOLDER, PUBLIC, RUN, THIRD, check, comparison, compile_report


def compile_view():
    archived, historical = compile_report()  # verifies the archived run, submitted answers, mappings and evidence
    from turingbench.essay_discriminator import frozen
    from turingbench.io import digest, read, sha256

    hold = frozen(FOLDER / "review-notices" / (THIRD + ".json"))
    check(hold["package_sha256"] == archived["package_sha256"] and hold["original_sha256"] == THIRD
          and hold["scope"] == "this_receipt_only" and hold["status"] == "pending_clarification",
          "This analysis applies only to the disputed 005 receipt")
    check(archived == read(PUBLIC / "human-intake-003.json"), "Historical report changed")
    jobs = frozen(RUN / "jobs.json")
    # No reviewer decisions, source information or expected labels enter this call.
    triage = audit_triage.replay(RUN)
    check(triage["plan_sha256"] == archived["model_plan_sha256"], "Unexpected model plan")
    rows = []
    for original, job in zip(historical, jobs, strict=True):
        a, b = (original["votes"][s] for s in ("reviewer-a", "reviewer-b"))
        same = a["status"] == b["status"] and a["status"] != "uncertain"
        exact = (same and a["severity"] == b["severity"] and a["axes"] == b["axes"]
                 and "uncertain" not in a["axes"].values())
        rows.append({**{k: original[k] for k in ("number", "conditions", "sentences", "model")},
                     "a": a, "b": b, "overall": a["status"] if same else None,
                     "strict": a["status"] if exact else None, "triage": triage["queue"][job["case_id"]]})
    strict = [r for r in rows if r["strict"]]
    overall = [r for r in rows if r["overall"]]
    previous = read(PUBLIC / "human-intake-002.json")
    check(len(strict) == previous["agreement"]["fully_agreed"] and
          len(overall) == previous["agreement"]["same_overall_status"], "A/B alignment differs from original pair")
    groups = Counter(r["triage"]["category"] for r in rows)
    check(dict(groups) == triage["category_counts"] == {"priority": 5, "advice": 5, "pass_candidate": 5},
          "Expected the original three 005 pools")
    flagged = {r["number"] for r in overall if r["overall"] == "defect"}
    priority = {r["number"] for r in rows if r["triage"]["category"] == "priority"}
    checked = {r["number"] for r in rows if r["triage"]["review"]}
    pools = [[r["number"] for r in rows if r["triage"]["category"] == k] for k in ("advice", "pass_candidate")]
    # Enumerate every possible pair of one sample per five-item pool, not just the displayed seed.
    draws = list(product(*pools))
    check(len(checked - priority) == 2 and len(draws) == 25, "Unexpected sampling plan")
    summaries = {
        "schema": "essay-audit-model-first-pilot/1", "source": "retrospective_on_existing_development_cases",
        "package_sha256": archived["package_sha256"], "model_plan_sha256": archived["model_plan_sha256"],
        "previous_report_sha256": digest(archived), "notice_sha256": digest(hold),
        "disputed_receipt_sha256": THIRD, "disputed_answers_set_aside": archived["adjudicated"],
        "reason": "Review reported in error; scope not specified. No inferred replacements.",
        "historical_results_preserved": True, "new_model_calls": 0, "human_replacement_validated": False,
        "human_labels": {"eligible_reviewers": 2, "source_groups": archived["source_groups"],
                         "strict_labels": len(strict), "strict_unresolved": len(rows) - len(strict),
                         "serious_defects_confirmed": sum(r["a"]["severity"] in ("major", "critical") for r in strict),
                         "serious_escape_rate": None, "unresolved_overall": len(rows) - len(overall)},
        "strict_comparison": comparison(strict, "strict"),
        "overall_agreement_diagnostic_only": comparison(overall, "overall"),
        "original_model_pass_candidates": sum(r["model"]["status"] == "pass" for r in rows),
        "triage": {**{k: v for k, v in triage.items() if k != "queue"},
                   "code_sha256": sha256(Path(audit_triage.__file__)),
                   "priority_with_both_raising_issues": len(priority & flagged),
                   "review_queue_with_both_raising_issues": len(checked & flagged),
                   "both_raising_issues_total": len(flagged),
                   "possible_one_per_pool_draws": len(draws),
                   "draws_covering_all_joint_concerns": sum(flagged <= priority | set(draw) for draw in draws),
                   "not_selected": len(rows) - len(checked), "actual_human_time_saving": None},
        "caveats": ["Selection rule designed after reviewing this pilot. No prospective test.",
                    "A/B agreement on existence does not establish shared evidence or severity.",
                    "No release, production accuracy or labor saving inferred from the queue."]}
    return summaries, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    summary, rows = compile_view()
    source = Path(__file__).with_name("audit-triage-005.template.html").read_text(encoding="utf-8")
    data = json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False).replace("<", "\\u003c")
    outputs = {PUBLIC / "review-status-004.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
               FOLDER / "model-first-004.html": source.replace("__DATA__", data)}
    for path, text in outputs.items():
        if path.exists() or options.verify:
            check(path.read_text(encoding="utf-8") == text, f"Result mismatch: {path.name}")
    for path, text in outputs.items():
        if not options.verify and not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as out:
                out.write(text)
    print(json.dumps({"verified": options.verify, "strict": summary["strict_comparison"],
                      "overall": summary["overall_agreement_diagnostic_only"], "trial": summary["triage"]}))


if __name__ == "__main__":
    main()
