"""Version-bound revision feedback; only explicit, unqualified approvals release work."""
from copy import deepcopy
import json
from pathlib import Path

from .expansion_intake import (COLLECTION, PUBLIC, REVISION, private_path,
                               validate_revision, write_once_or_same)
from .essay_discriminator import frozen, immutable, stamp
from .io import Invalid, digest, read, sha256

RECEIPTS = Path("outputs/essay-paired-004/revision-reviews")
REPORT = PUBLIC / "human-review-002.json"
NEXT = COLLECTION / "revisions/conditions-003.json"
FEEDBACK_SHA256 = "0f7ea08eb4842ae9bdb240aee52a06b362a88d06968199769dcf425116276fb6"


def receive(root, path, proposal_path=REVISION):
    review = validate_revision(root, path, proposal_path)
    raw_sha = sha256(path)
    directory = private_path(root, root / RECEIPTS)
    for prior in directory.glob("*/receipt.json"):
        previous = frozen(prior)
        if (previous["proposal_sha256"] == review["proposal_sha256"]
                and previous["reviewer"] == review["reviewer"].strip()):
            if previous["original_sha256"] != raw_sha:
                raise Invalid("Same reviewer already received; resolve a correction explicitly")
            if sha256(prior.parent / "original.json") != raw_sha:
                raise Invalid("Previously received original changed")
            return previous
    folder = directory / raw_sha
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "original.json").open("xb") as stream:
        stream.write(path.read_bytes())
    receipt = {"schema": "essay-expansion-revision-intake/1", "received_at": stamp(),
               "proposal_sha256": review["proposal_sha256"], "original_sha256": raw_sha,
               "reviewer": review["reviewer"].strip(), "exported_at": review.get("exported_at"),
               "source_filename": path.name, "works": len(review["items"]),
               "method": "unblinded_conditions_reconfirmation", "blind_source_trials": 0}
    immutable(folder / "receipt.json", receipt)
    return receipt


def summary(root, receipt, proposal_path=REVISION, *, review_id="expansion-004-revision-001"):
    original = root / RECEIPTS / receipt["original_sha256"] / "original.json"
    if sha256(original) != receipt["original_sha256"]:
        raise Invalid("Revision receipt no longer matches the original bytes")
    review = validate_revision(root, original, proposal_path)
    proposal = read(root / proposal_path)
    rows = []
    for row in proposal["records"]:
        vote = review["items"][row["source_id"]]
        approved = vote["decision"] == "approve" and not vote["note"].strip()
        rows.append({"source_id": row["source_id"], "author": row["author"], "title": row["title"],
                     "submitted_decision": vote["decision"], "has_note": bool(vote["note"].strip()),
                     "conditions_sha256": row["conditions_sha256"],
                     "reference_sha256": row["reference_sha256"],
                     "conditions_and_scope_approved": approved,
                     "curator_action": "regenerate_both_models" if approved else "followup_needed"})
    parent_report = read(root / PUBLIC / "human-review-001.json")
    parent_receipt = frozen(root / "outputs/essay-paired-004/human-reviews" /
                            parent_report["private_original_sha256"] / "receipt.json")
    same_reviewer = parent_receipt["reviewer"] == receipt["reviewer"]
    if not same_reviewer:
        raise Invalid("This followup summary is for the same source reviewer; triage another reviewer separately")
    return {"schema": "essay-expansion-revision-report/1", "review_id": review_id,
            "proposal_sha256": digest(proposal), "private_original_sha256": receipt["original_sha256"],
            "method": "unblinded_conditions_reconfirmation", "reviewers_in_this_submission": 1,
            "new_reviewers_added_to_collection": 0, "reviewed_works": len(rows),
            "approved_conditions": sum(r["conditions_and_scope_approved"] for r in rows),
            "pending_conditions": sum(not r["conditions_and_scope_approved"] for r in rows),
            "formal_accepted": 0, "blind_source_trials": 0, "rows": rows,
            "notes": ["保留实际选项；有修改备注的认可仍需处理，不自动放行。",
                      "同一位来源评审的后续复核，不增加独立评审人数。",
                      "认可共同写作条件与正文范围，不等于认可尚未生成的稿件或校准判别器。"]}


def confirm_next(root, path):
    receipt = receive(root, path, NEXT)
    report = summary(root, receipt, NEXT, review_id="expansion-004-revision-002")
    write_once_or_same(root / PUBLIC / "human-review-003.json", report)
    return {"reviewed_works": report["reviewed_works"], "approved_conditions": report["approved_conditions"],
            "pending_conditions": report["pending_conditions"], "new_reviewers": 0,
            "report": str(root / PUBLIC / "human-review-003.json")}


def propose(root, report):
    if report["private_original_sha256"] != FEEDBACK_SHA256:
        raise Invalid("This proposal responds to one actual revision review only")
    parent = read(root / REVISION)
    if report["proposal_sha256"] != digest(parent):
        raise Invalid("Parent revision changed")
    decisions = {r["source_id"]: r["submitted_decision"] for r in report["rows"]}
    if decisions != {"essay-004-city-memory": "revise", "essay-004-nanxiong-day": "approve"}:
        raise Invalid("Review decisions differ from the feedback addressed here")
    row = deepcopy(next(r for r in parent["records"] if r["source_id"] == "essay-004-city-memory"))
    before = deepcopy(row["conditions"])
    conditions = row["conditions"]
    conditions["materials"][0] = before["materials"][0].removesuffix("。") + "，感到忧伤，也珍惜相守。"
    conditions["materials"][1] = before["materials"][1].removesuffix("。") + "，既厌倦又感到安定。"
    conditions["material_scope"] = before["material_scope"].replace(
        "情绪与情感：", "情绪与情感：素材第1、2条中的情绪也是共同写作条件，应保留其含义，可通过场景、动作或语气含蓄表达，不要求复述情绪名称。它们是叙述者的主观感受，不作为独立史实核验。")
    row.update(parent_conditions_sha256=digest(before), conditions_sha256=digest(conditions),
               previous_material_scope=before["material_scope"],
               changed_materials=[{"material": f"M{i+1}", "before": before["materials"][i],
                                   "after": conditions["materials"][i]} for i in (0, 1)],
               review_note_summary="评审要求允许素材保留明确的情绪，尤其是第1、2条末尾的感受。",
               treatment="将两条情绪补回相应素材，允许用自己的措辞含蓄表达；其他素材、篇幅和拟人修辞边界保持上一份修订。正文范围仍待明确。",
               human_approved=False, status="proposed_pending_reconfirmation", scope_needs_reconfirmation=True)
    return {"schema": "essay-expansion-conditions-revision/1", "revision": "conditions-003",
            "parent_catalog_sha256": parent["parent_catalog_sha256"], "parent_proposal_sha256": digest(parent),
            "based_on_review_sha256": report["private_original_sha256"], "author": "assistant_after_human_feedback",
            "status": "proposed_pending_reconfirmation", "records": [row],
            "already_approved_sources": [r["source_id"] for r in report["rows"] if r["conditions_and_scope_approved"]],
            "unchanged_sources": parent["unchanged_sources"], "generation_status": "not_started_for_new_conditions",
            "required_new_generations_after_confirmation": 2,
            "old_generations_policy": "Preserve all prior drafts and scores. Only explicitly approved conditions and scope release new generation."}


def build(root, receipt):
    report = summary(root, receipt)
    proposal = propose(root, report)
    write_once_or_same(root / REPORT, report)
    write_once_or_same(root / NEXT, proposal)
    for row in proposal["records"]:
        write_once_or_same(root / COLLECTION / "revisions/conditions-003" / row["source_id"] / "conditions.json", row["conditions"])
    payload = {"human_review": read(root / PUBLIC / "human-review-001.json"), "proposal": proposal,
               "proposal_sha256": digest(proposal), "ui": {
                   "title": "只剩王安忆篇需要确认", "intro": "黑陶篇的共同写作条件和正文范围已获认可，已转入重新生成。其余三篇沿用原条件。王安忆篇按你的意见把情绪补回素材，第1、2条的改动见下方。",
                   "notice": "这次只看王安忆篇：核对两条情绪要求，并确认是否保留全文。选择后导出本篇复核结果。黑陶篇无需重审。",
                   "stats": [["5", "篇来源已审核"], ["3", "篇沿用原条件"], ["1", "篇修订已认可"], ["1", "篇修订待确认"]],
                   "next": "王安忆篇确认后，再按新条件生成两家模型的稿件。黑陶篇独立推进，旧条件、旧稿和旧分数继续保留。", "review_note": "上表为第一轮原始选择。第二轮复核已认可黑陶篇；王安忆篇选“仍需修改”。两轮是同一人的连续复核。"}}
    template = (root / "scripts/expansion-revision.template.html").read_text(encoding="utf-8")
    html = template.replace("__REVISION_DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    for target in (root / PUBLIC / "review-002.html", root / "private/essay-paired-004/review-002.html"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html, encoding="utf-8")
    for old in (root / PUBLIC / "review-001.html", root / "private/essay-paired-004/review-001.html"):
        if old.exists():
            page = old.read_text(encoding="utf-8")
            if 'id="reconfirmation-received"' not in page:
                page = page.replace('<header>', '<header><div class="notice" id="reconfirmation-received">这份复核已登记：黑陶篇认可，王安忆篇需修改。请到 <a href="review-002.html">王安忆篇条件确认页</a> 继续；本页保留上一版内容。</div>', 1)
                old.write_text(page, encoding="utf-8")
    return {"approved_conditions": report["approved_conditions"], "pending_conditions": report["pending_conditions"],
            "proposal_sha256": digest(proposal), "page": str(root / "private/essay-paired-004/review-002.html")}
