"""Replay an existing paired pilot locally. Never calls a model."""
import argparse
import json
from pathlib import Path
import sys

from run_essay_paired import (ROOT, RUN, CARDS, PREVIOUS, checked, code_hashes, discriminator,
                              frozen, generator, quality, digest, Invalid, read, present)
from turingbench.io import write


def require(condition, message):
    if not condition:
        raise Invalid(message)


def report(run=RUN):
    plan = frozen(run/"plan.json")
    ds = frozen(run/"dataset.json",plan["dataset_digest"])
    require(code_hashes() == plan["code_sha256"] and digest(read(CARDS)) == plan["cards_digest"], "Freeze mismatch")
    calls, results, receipt_hashes = {}, {}, {}
    for group, items in ds.items():
        folder = run/group
        require(frozen(folder/"started.json")["plan"] == digest(plan), "Foreign run")
        require(frozen(folder/"finished.json")["items"] == len(items), "Incomplete group")
        require({p.stem for p in (folder/"results").glob("*.json")} == {i["id"] for i in items}, "Extra or missing results")
        traces, rows = set(), {}
        for i in items:
            ident, common = i["id"], i["conditions"]
            row = frozen(folder/"results"/(ident+".json"))
            require(row["id"] == ident, "Foreign result")

            def replay(kind, role, expected):
                target = folder/"traces"/ident/(kind+".json")
                req = frozen(target.with_suffix(".request.json"))
                res = frozen(target)
                traces.add(target)
                temp, tokens = plan["parameters"][role]
                require(req["prompt"] == expected and req["kind"] == kind and req["system"] == plan["systems"][role]
                        and req["parameters"]["temperature"] == temp and req["parameters"]["max_tokens"] == tokens
                        and res["request_sha256"] == digest(req), "Mismatched model request")
                if res["status"] == "failed":
                    return None
                receipt = res["receipt"]
                require(receipt["requested_model"] == plan["provider"]["model"]
                        and receipt["prompt_sha256"] == digest({"system":req["system"],"prompt":expected})
                        and receipt["temperature"] == temp and receipt["max_tokens"] == tokens
                        and receipt["thinking"] == (req["parameters"]["thinking"] or "provider_default"), "Mismatched receipt")
                receipt_hashes[target.relative_to(run).as_posix()] = digest(receipt)
                return res["raw"] if receipt["stop_reason"] in ("stop","end_turn") else None

            def q(text, kind):
                return checked(replay(kind,"q",quality.prompt(common,text)),quality.prediction,common,text)

            if group != "fresh":
                require(row["quality"] == q(i["text"],"quality"), "Changed content result")
                if group == "regression":
                    old = "fresh" if ident.startswith("quality-fresh-") else "regression"
                    original = frozen(PREVIOUS/old/"results"/(ident+".json"),i["result_digest"])
                    require(original["text"] == i["text"] and original["quality"]["status"] == i["old_status"], "Old result mismatch")
            else:
                raw = replay("draft","g",generator.draft_prompt(common))
                text = present(raw) if raw else ""
                for revision in (1,2):
                    if not text or generator.objective(text,common,True)["passed"]:
                        break
                    edit = generator.select_edit(text,common,revision)
                    raw_edit = replay("edit"+str(revision),"edit",generator.edit_prompt(common,text,edit))
                    if raw_edit:
                        proposed = generator.replace_span(text,edit,present(raw_edit))
                        if generator.distance(proposed,common) < generator.distance(text,common):
                            text = proposed
                objective = generator.objective(text,common,bool(raw))
                require(text == row["text"] and objective == row["objective"] and digest(i["human"]) == i["body_sha256"], "Body drift")
                expected_q, expected_d = {}, {}
                for label in i["classification_order"]:
                    body = text if label == "ai" else i["human"]
                    if body:
                        expected_q[label] = q(body,"quality-"+label)
                    if objective["passed"]:
                        raw_d = replay("source-"+label,"d",json.dumps({"conditions":common,"article":body},ensure_ascii=False))
                        expected_d[label] = checked(raw_d,discriminator.prediction,body,plan["thresholds"])
                require(row["q"] == expected_q and row["d"] == expected_d, "Paired prediction drift")
            rows[ident] = row
        require({p for p in (folder/"traces").glob("*/*.json")} == traces | {p.with_suffix(".request.json") for p in traces},
                "Uncounted or missing trace")
        calls[group], results[group] = len(traces), rows
    require(sum(calls.values()) <= plan["budget"]["total"], "Exceeded budget")
    reg = results["regression"]
    anchors = []
    reviews = ROOT/"03_curation/collections/essay-next-001/generated-content-reviews"
    for f in sorted(reviews.glob("essay-content-review-*.json")):
        for j in read(f)["judgments"]:
            old = frozen(ROOT/"outputs/essay-generator-001-validation/results"/(j["source_id"]+".json"))
            finding = old["quality"]["prediction"]["unsupported_details"][j["finding_index"]]
            require(digest(old["final_text"]) == j["final_text_sha256"] and digest(finding) == j["finding_sha256"], "Gold binding mismatch")
            row = reg[j["source_id"]]["quality"].get("prediction",{})
            ends = [e["end"]-1 for e in finding["occurrences"]]
            claims = [c for c in row.get("claims",[]) if any(c["evidence"]["start"] <= x < c["evidence"]["end"] for x in ends)]
            statuses = sorted({c["status"] for c in claims})
            target = "defect" if j["verdict"] == "confirmed_defect" else "detail"
            anchors.append({"case":j["issue_summary"],"expected":target,"located_as":statuses,"exact":statuses==[target],
                            "same_disposition":bool(statuses) and (statuses==["defect"] if target=="defect" else set(statuses)<= {"supported","detail"})})
    controls = []
    for i in ds["controls"]:
        outcome = results["controls"][i["id"]]["quality"]
        actual = outcome.get("prediction",{}).get("status",outcome["status"])
        controls.append({"id":i["id"],"expected":i["expected"],"actual":actual,"correct":actual==i["expected"]})
    all_d, matched, qualified = [], [], []
    qualified_pairs = 0
    q_counts = {}
    sources = []
    for i in ds["fresh"]:
        r = results["fresh"][i["id"]]
        is_matched = r["objective"]["passed"]
        both = is_matched and all(r["q"].get(k,{}).get("prediction",{}).get("status") == "pass" for k in ("human","ai"))
        qualified_pairs += int(both)
        sources.append({"id":i["id"],"snapshot_sha256":i["snapshot_sha256"],"reference_body_digest":i["body_sha256"],
                        "reference_characters":i["reference_characters"],"conditions":i["conditions"],"scope_passed":is_matched})
        for label in ("ai","human"):
            status = r["q"].get(label,{}).get("prediction",{}).get("status","unavailable")
            q_counts[status] = q_counts.get(status,0)+1
            side = {"source_group":i["author_group"],"label":label,"length_ok":is_matched,"generation_complete":r["objective"]["complete"]}
            if pred := r["d"].get(label,{}).get("prediction"):
                side["prediction"] = pred
            all_d.append(side)
            if is_matched:
                matched.append(side)
            if both:
                qualified.append(side)
    return {"schema":"essay-paired-report/1", "plan_digest":digest(plan),"provider":plan["provider"]["model"],
            "budget":plan["budget"],"calls":calls,"receipts_digest":digest(receipt_hashes),
            "regression":{"planned":len(reg),"previous_valid":sum(i["old_status"]=="validated" for i in ds["regression"]),
                          "valid":sum(r["quality"]["status"]=="valid" for r in reg.values()),"human_anchors":anchors},
            "controls":{"items":controls,"provenance":"assistant-labeled minimal changes; no independent adjudication"},
            "new":{"planned_pairs":len(sources),"length_matched_pairs":len(matched)//2,"symmetric_q_pass_pairs":qualified_pairs,
                   "q_article_decisions":q_counts,"sources":sources},
            "d":{"all_planned":discriminator.metrics(all_d),"matched":discriminator.metrics(matched),
                 "matched_ba_ci95_author_bootstrap":discriminator.cluster_ci(matched),"q_pass_both":discriminator.metrics(qualified)},
            "human_reviewed_new_pairs":0,"actual_generator_families":1,"calibrated":False,"rsi_improvement":None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare",type=Path)
    ap.add_argument("--write",type=Path)
    args = ap.parse_args()
    r = report()
    if args.compare:
        require(read(args.compare) == r, "Published report differs")
    if args.write:
        if args.write.exists():
            raise Invalid("Report path exists")
        write(args.write,r)
    print(json.dumps({"report_digest":digest(r),"calls":r["calls"],"length_matched":r["new"]["length_matched_pairs"],
                      "qualified":r["new"]["symmetric_q_pass_pairs"]},ensure_ascii=False))
