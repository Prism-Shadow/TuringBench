"""Current versions and an unblinded, quote-bound desk for regenerated drafts."""
import json
from pathlib import Path

from . import expansion_intake as intake, expansion_followup as followup
from .essay_discriminator import frozen, immutable, stamp
from .essay_generator import objective
from .io import Invalid, digest, fields, read, sha256
from collections import Counter

COLLECTION = intake.COLLECTION
PUBLIC = intake.PUBLIC
PRIVATE = Path("private/essay-paired-004")
BUNDLE = PRIVATE / "content-review-001.bundle.json"
RECEIPTS = Path("outputs/essay-paired-004/content-reviews")
RUNS = {"essay-004-city-memory": Path("outputs/essay-paired-004-conditions-003-run-001"),
        "essay-004-nanxiong-day": Path("outputs/essay-paired-004-conditions-002-run-001")}
FACT = {"deviation", "detail", "brief_gap", "uncertain"}
STYLE = {"awkward", "acceptable", "uncertain"}


def current(root):
    catalog = read(root / COLLECTION / "catalog.json")
    first = read(root / PUBLIC / "human-review-001.json")
    receipt = frozen(root / intake.RECEIPTS / first["private_original_sha256"] / "receipt.json")
    if intake.summary(root, receipt) != first:
        raise Invalid("First source review no longer matches its recorded votes")
    approved = {}
    review_hashes = [digest(first)]
    for revision, report_name, review_id in ((intake.REVISION, "human-review-002.json", "expansion-004-revision-001"),
                                            (followup.NEXT, "human-review-003.json", "expansion-004-revision-002")):
        report = read(root / PUBLIC / report_name)
        receipt = frozen(root / followup.RECEIPTS / report["private_original_sha256"] / "receipt.json")
        if followup.summary(root, receipt, revision, review_id=review_id) != report:
            raise Invalid("Revision report disagrees with actual submitted choices")
        proposal = read(root / revision)
        review_hashes.append(digest(report))
        for row in report["rows"]:
            if row["conditions_and_scope_approved"]:
                updated = next(r for r in proposal["records"] if r["source_id"] == row["source_id"])
                approved[row["source_id"]] = (proposal["revision"], updated, report_name)
    originals = {r["source_id"] for r in first["rows"] if r["curator_action"] == "keep_current_conditions"}
    status_rows, drafts = [], []
    for source in catalog["records"]:
        sid = source["id"]
        if sid in approved:
            version, revised, review_name = approved[sid]
            conditions = revised["conditions"]
            if revised["reference_sha256"] != source["reference_sha256"] or revised["reference_scope"] != source["recipe"]:
                raise Invalid("This batch does not change reference text boundaries")
        elif sid in originals:
            conditions, version, review_name = source["conditions"], "original", "human-review-001.json"
        else:
            raise Invalid("A pending source cannot enter the current confirmed set")
        row = {"source_id": sid, "author": source["author"], "title": source["title"], "version": version,
               "conditions_sha256": digest(conditions), "reference_sha256": source["reference_sha256"],
               "conditions_status": "confirmed_for_generation", "review_report": review_name, "models": {}}
        for family in ("deepseek", "claude"):
            ident = sid + "--" + family
            if sid in RUNS:
                run = RUNS[sid]
                gen_path, q_path = run / "results" / (ident + ".json"), run / "quality/results" / (ident + ".json")
            elif family == "deepseek":
                run = Path("outputs/essay-paired-004")
                gen_path, q_path = run / "generation/results" / (ident + ".json"), run / "quality/results" / (ident + ".json")
            else:
                run = Path("outputs/essay-paired-004-claude-cli-001")
                gen_path, q_path = run / "results" / (sid + ".json"), run / "quality/results" / (sid + ".json")
            gen, check = frozen(root / gen_path), frozen(root / q_path)
            if gen["conditions_sha256"] != digest(conditions):
                raise Invalid("Draft was generated under different conditions")
            if objective(gen["text"], conditions, gen["status"] == "returned") != gen["objective"]:
                raise Invalid("Draft objective metrics changed")
            row["models"][family] = {"run": run.name, "text_sha256": digest(gen["text"]),
                                      "generation_status": gen["status"], "objective": gen["objective"],
                                      "quality_protocol": check["status"], "quality_verdict": check.get("prediction", {}).get("status")}
            if sid in RUNS:
                drafts.append({"id": ident, "source_id": sid, "author": source["author"], "title": source["title"],
                               "family": family, "version": version, "conditions": conditions,
                               "conditions_sha256": digest(conditions), "text": gen["text"], "text_sha256": digest(gen["text"]),
                               "objective": gen["objective"], "quality": check, "issues": []})
        status_rows.append(row)
    status = {"schema": "essay-expansion-current-set/1", "review_report_sha256": review_hashes,
              "catalog_sha256": digest(catalog), "unique_source_works": len(status_rows),
              "source_reviewers": 1, "conditions_confirmed": len(status_rows), "conditions_pending": 0,
              "current_generations": sum(r["generation_status"] == "returned" for row in status_rows for r in row["models"].values()),
              "regenerated_drafts": len(drafts), "formal_accepted": 0, "source_blind_trials": 0,
              "human_content_review_status": "pending", "discriminator_status": "not_calibrated", "rows": status_rows}
    return status, drafts


def add_issue(draft, kind, quote, reason, material_indices, origin, key, evidence_start=None):
    if quote and quote not in draft["text"]:
        raise Invalid("Issue quote is not in its bound draft")
    if any(type(i) is not int or not 0 <= i < len(draft["conditions"]["materials"]) for i in material_indices):
        raise Invalid("Invalid material locator")
    if quote and evidence_start is None and draft["text"].count(quote) > 1:
        raise Invalid("Repeated quote needs its exact occurrence offset")
    start = evidence_start if quote and evidence_start is not None else draft["text"].index(quote) if quote else None
    if quote and (type(start) is not int or start < 0 or draft["text"][start:start+len(quote)] != quote):
        raise Invalid("Evidence offset does not match the quoted text")
    draft["issues"].append({"id": draft["id"] + "--" + key, "kind": kind, "quote": quote,
                            "start": start, "end": start + len(quote) if quote else None,
                            "reason": reason, "material_indices": material_indices, "origin": origin})


def build(root):
    status, drafts = current(root)
    by_id = {row["id"]: row for row in drafts}
    travel_notes = read(root / RUNS["essay-004-nanxiong-day"] / "curator-notes.json")
    for n, note in enumerate(travel_notes["observations"]):
        draft = by_id["essay-004-nanxiong-day--" + note["family"]]
        if draft["text_sha256"] != note["text_sha256"]:
            raise Invalid("Prior curator observation belongs to a different draft")
        kind = "expression" if note["kind"] == "instruction_echo" else "material"
        add_issue(draft, kind, note["quote"], note["reason"], [3] if kind == "material" else [], "assistant_curator", f"prior-{n+1}", note["start"])
    city_run = root / RUNS["essay-004-city-memory"]
    city_notes = read(city_run / "curator-notes.json")
    if city_notes["plan_sha256"] != digest(frozen(city_run / "plan.json")):
        raise Invalid("Curator notes belong to another generation run")
    for note in city_notes["observations"]:
        draft = by_id["essay-004-city-memory--" + note["family"]]
        if draft["text_sha256"] != note["text_sha256"]:
            raise Invalid("Curator quote belongs to a different text")
        add_issue(draft, note["kind"], note["quote"], note["reason"], note["material_indices"],
                  "assistant_curator", note["key"], note["start"])
    for draft in drafts:
        prediction = draft["quality"].get("prediction", {})
        for key, check in prediction.get("checks", {}).items():
            if check["status"] not in {"covered", "pass"}:
                evidence = check.get("evidence") or {}
                indices = [int(key[1:])-1] if key.startswith("M") else []
                add_issue(draft, "material", evidence.get("text", ""), check["reason"], indices, "quality_model", "q-"+key, evidence.get("start"))
        for n, claim in enumerate(prediction.get("claims", [])):
            if claim["status"] in {"defect", "uncertain"}:
                add_issue(draft, "material", claim["evidence"]["text"], claim["reason"], [], "quality_model", f"q-claim-{n}", claim["evidence"]["start"])
    bundle = {"schema": "essay-regenerated-reading/1", "status": status, "drafts": drafts,
              "method": "unblinded_generated_content_checks", "review_scope": "specific_issues_not_whole_draft_acceptance"}
    intake.write_once_or_same(root / BUNDLE, bundle)
    intake.write_once_or_same(root / PUBLIC / "current-set-001.json", status)
    overview = {**{k: status[k] for k in ("unique_source_works", "source_reviewers", "conditions_confirmed", "conditions_pending", "current_generations", "regenerated_drafts")},
                "bundle_sha256": digest(bundle), "issues": sum(len(d["issues"]) for d in drafts),
                "method": bundle["method"], "formal_accepted": 0, "source_blind_trials": 0}
    intake.write_once_or_same(root / PUBLIC / "content-review-001.json", overview)
    template = (root / "scripts/regeneration-review.template.html").read_text(encoding="utf-8")
    payload = json.dumps({"bundle": bundle, "bundle_sha256": digest(bundle)}, ensure_ascii=False).replace("<", "\\u003c")
    page = root / PRIVATE / "content-review-001.html"
    page.write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
    return {**overview, "page": str(page)}


def validate(bundle, data, *, allow_draft=False):
    fields(data, {"schema", "bundle_sha256", "kind", "reviewer", "items", "draft_notes"}, {"exported_at"})
    if data["schema"] != "essay-regeneration-check/1" or data["bundle_sha256"] != digest(bundle):
        raise Invalid("Review belongs to different draft texts or conditions")
    kinds = {"partial", "final", "draft"} if allow_draft else {"partial", "final"}
    if data["kind"] not in kinds or not isinstance(data["reviewer"], str):
        raise Invalid("Expected an actual partial/final review")
    if data["kind"] != "draft" and not data["reviewer"].strip():
        raise Invalid("Reviewer code required")
    issues = {issue["id"]: issue for draft in bundle["drafts"] for issue in draft["issues"]}
    fields(data["items"], set(issues))
    fields(data["draft_notes"], {draft["id"] for draft in bundle["drafts"]})
    answered = 0
    for ident, issue in issues.items():
        item = data["items"][ident]
        fields(item, {"decision", "note"})
        options = FACT if issue["kind"] == "material" else STYLE
        if not isinstance(item["decision"], str) or item["decision"] not in options | {""} or not isinstance(item["note"], str):
            raise Invalid("Invalid content-check decision")
        answered += item["decision"] != ""
    if any(not isinstance(value, str) for value in data["draft_notes"].values()):
        raise Invalid("Draft notes must be text")
    if data["kind"] == "final" and answered != len(issues):
        raise Invalid("Final review requires all listed issues, not overall condition approval")
    if data["kind"] == "partial" and not answered and not any(v.strip() for v in data["draft_notes"].values()):
        raise Invalid("Empty work is a draft, not a submitted review")
    return {"answered_issues": answered, "total_issues": len(issues)}


def receive(root, path, supersedes=None):
    bundle, data = read(root / BUNDLE), read(path)
    result = validate(bundle, data)
    raw_sha = sha256(path)
    directory = root / RECEIPTS
    if (directory / raw_sha / "receipt.json").exists():
        receipt = frozen(directory / raw_sha / "receipt.json")
        if sha256(directory / raw_sha / "original.json") != raw_sha:
            raise Invalid("Saved original changed")
        return {**result, "original_sha256": raw_sha, "duplicate": True}
    previous = [frozen(p) for p in directory.glob("*/receipt.json")]
    same = [r for r in previous if r["reviewer"] == data["reviewer"].strip() and r["bundle_sha256"] == data["bundle_sha256"]]
    replaced = {r.get("supersedes") for r in same}
    latest = [r for r in same if r["original_sha256"] not in replaced]
    if len(latest) > 1:
        raise Invalid("Resolve multiple active submissions before receiving another")
    parent = latest[0]["original_sha256"] if latest else None
    if supersedes is not None and supersedes != parent:
        raise Invalid("Correction must name the current submission hash")
    if parent:
        old = read(directory / parent / "original.json")
        for ident, answer in old["items"].items():
            if (answer["decision"] or answer["note"]) and data["items"][ident] != answer and supersedes is None:
                raise Invalid("Changed prior answers require an explicit correction with --supersedes")
        for ident, note in old["draft_notes"].items():
            if note and data["draft_notes"][ident] != note and supersedes is None:
                raise Invalid("Changed prior notes require an explicit correction with --supersedes")
    folder = directory / raw_sha
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "original.json").open("xb") as stream:
        stream.write(path.read_bytes())
    immutable(folder / "receipt.json", {"schema": "essay-regeneration-check-intake/1", "received_at": stamp(),
              "original_sha256": raw_sha, "bundle_sha256": data["bundle_sha256"], "reviewer": data["reviewer"].strip(),
              "supersedes": parent, "explicit_correction": supersedes is not None, "method": bundle["method"], **result})
    return {**result, "original_sha256": raw_sha, "duplicate": False, "source_blind_trials": 0,
            "whole_draft_acceptance_inferred": False}


def received_summary(root, original_sha256):
    """Summarize actual selected-case judgments without disclosing aliases or comments."""
    folder = root / RECEIPTS / original_sha256
    receipt = frozen(folder / "receipt.json")
    if sha256(folder / "original.json") != original_sha256 or receipt["original_sha256"] != original_sha256:
        raise Invalid("Review receipt and original bytes disagree")
    bundle, review = read(root / BUNDLE), read(folder / "original.json")
    validate(bundle, review)
    if receipt["bundle_sha256"] != digest(bundle):
        raise Invalid("Receipt belongs to another review bundle")
    rows = []
    actions = {"deviation": "repair_semantics", "awkward": "repair_expression", "detail": "keep_detail",
               "acceptable": "keep_expression", "brief_gap": "review_conditions", "uncertain": "needs_adjudication", "": "unanswered"}
    for draft in bundle["drafts"]:
        for issue in draft["issues"]:
            answer = review["items"][issue["id"]]
            rows.append({"issue_id": issue["id"], "source_id": draft["source_id"], "family": draft["family"],
                         "kind": issue["kind"], "conditions_sha256": draft["conditions_sha256"],
                         "text_sha256": draft["text_sha256"], "submitted_decision": answer["decision"],
                         "has_note": bool(answer["note"].strip()), "curator_action": actions[answer["decision"]],
                         "prior_quality_protocol": draft["quality"]["status"],
                         "prior_quality_verdict": draft["quality"].get("prediction", {}).get("status")})
    return {"schema": "essay-generated-content-human-report/1", "bundle_sha256": digest(bundle),
            "private_original_sha256": original_sha256, "reviewers_in_this_submission": 1,
            "review_scope": "five_targeted_issues_not_random_sample_or_full_draft_acceptance",
            "kind": review["kind"], "decision_counts": dict(Counter(row["submitted_decision"] for row in rows)),
            "confirmed_deviations_with_prior_q_pass": sum(r["submitted_decision"] == "deviation"
                and r["prior_quality_protocol"] == "valid" and r["prior_quality_verdict"] == "pass" for r in rows),
            "affected_drafts_needing_repair": len({(r["source_id"], r["family"]) for r in rows if r["curator_action"].startswith("repair_")}),
            "rows": rows, "source_blind_trials": 0, "formal_accepted": 0,
            "whole_draft_acceptance_inferred": False, "machine_scores_changed": False,
            "notes": ["两处素材偏离是本次定点核对发现的漏检案例，不能估算整体漏检率。",
                      "新增时间细节按本次实际人审结论保留，不从时间词本身自动推出关键事实编造。",
                      "表达生硬与素材偏离分别登记，原始代号和备注只保存在本机。"]}
