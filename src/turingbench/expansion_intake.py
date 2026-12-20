"""Receive actual source-selection votes without rewriting frozen experiment inputs."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .essay_expansion import COLLECTION, private_path, validate_review
from .essay_discriminator import frozen, immutable, stamp
from .io import Invalid, digest, fields, read, sha256, write

RECEIPTS = Path("outputs/essay-paired-004/human-reviews")
PUBLIC = Path("validation/essay-paired-004")
REVISION = COLLECTION / "revisions/conditions-002.json"
PROPOSAL_REVIEW_SHA256 = "6b64fc9854c508c9c89641db17bab87c53bbd88142ffa08de16d0d55bfcafb73"


def receive(root: Path, path: Path) -> dict:
    review = validate_review(root, path)
    original = path.read_bytes()
    raw_sha = hashlib.sha256(original).hexdigest()
    directory = private_path(root, root / RECEIPTS)
    for previous in directory.glob("*/receipt.json"):
        item = frozen(previous)
        if (item["catalog_sha256"] == review["catalog_sha256"]
                and item["reviewer"] == review["reviewer"].strip()):
            if item["original_sha256"] != raw_sha:
                raise Invalid("Same reviewer already received; preserve both and explicitly resolve a correction")
            if sha256(previous.parent / "original.json") != raw_sha:
                raise Invalid("Previously received original changed")
            return item
    folder = directory / raw_sha
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "original.json").open("xb") as stream:
        stream.write(original)
    receipt = {"schema": "essay-expansion-intake/1", "received_at": stamp(),
               "catalog_sha256": review["catalog_sha256"], "original_sha256": raw_sha,
               "reviewer": review["reviewer"].strip(), "exported_at": review.get("exported_at"),
               "source_filename": path.name, "works": len(review["items"]),
               "method": "unblinded_source_curation", "blind_source_trials": 0,
               "formal_acceptance_inferred": False}
    immutable(folder / "receipt.json", receipt)
    return receipt


def summary(root: Path, receipt: dict) -> dict:
    original = root / RECEIPTS / receipt["original_sha256"] / "original.json"
    if sha256(original) != receipt["original_sha256"]:
        raise Invalid("Received original hash mismatch")
    review = validate_review(root, original)
    catalog = read(root / COLLECTION / "catalog.json")
    rows = []
    for r in catalog["records"]:
        vote = review["items"][r["id"]]
        # A note requires curator attention. It does not turn a positive vote into a negative one.
        followup = (bool(vote["note"].strip()) or vote["fairness"] != "fair" or vote["scope"] != "complete"
                    or vote["quality"] != "good" or vote["familiarity"] != "unseen")
        rows.append({"source_id": r["id"], "author": r["author"], "title": r["title"],
                     "submitted": {k: vote[k] for k in ("quality", "familiarity", "fairness", "scope")},
                     "has_note": bool(vote["note"].strip()),
                     "curator_action": "followup_needed" if followup else "keep_current_conditions",
                     "new_conditions_approved": False})
    result = {"schema": "essay-expansion-human-report/1", "review_id": "expansion-004-human-001",
              "catalog_sha256": digest(catalog), "private_original_sha256": receipt["original_sha256"],
              "method": "unblinded_source_curation", "reviewers": 1, "reviewed_works": len(rows),
              "submitted_counts": {k: dict(Counter(row["submitted"][k] for row in rows))
                                   for k in ("quality", "familiarity", "fairness", "scope")},
              "curator_counts": dict(Counter(r["curator_action"] for r in rows)),
              "formal_accepted": 0, "blind_source_trials": 0, "rows": rows,
              "notes": ["原始答卷及评审代号仅保存在本机；公开结果不改写实际选择。",
                        "正面选项伴随修改备注时，保留选项，同时登记后续处理。",
                        "本轮是具名来源审核，不是人机来源盲评；旧意见不自动批准新条件。"]}
    return result


def propose(root: Path, report: dict) -> dict:
    """The curator's concrete response to this received review, never new human votes."""
    if report["private_original_sha256"] != PROPOSAL_REVIEW_SHA256:
        raise Invalid("This proposal is bound to one reviewed submission; triage other feedback separately")
    catalog = read(root / COLLECTION / "catalog.json")
    if report["catalog_sha256"] != digest(catalog):
        raise Invalid("Report no longer matches the parent catalog")
    source = {r["id"]: r for r in catalog["records"]}
    city_id, travel_id = "essay-004-city-memory", "essay-004-nanxiong-day"
    actions = {r["source_id"]: r["curator_action"] for r in report["rows"]}
    if {sid for sid, action in actions.items() if action == "followup_needed"} != {city_id, travel_id}:
        raise Invalid("This proposal is specific to the two reviewed items; examine a different review separately")
    city = deepcopy(source[city_id]["conditions"])
    city["materials"][0] = "20世纪90年代，母亲多病，几乎每年都住一次医院。叙述者有时独自、有时陪母亲，从病房楼的高处侧窗看旧弄堂的屋顶和夕阳中归巢的鸽子。"
    city["materials"][1] = "叙述者在这座城市长大，熟悉日常生活，却常说不清道路之间的关系；短期停留的异地反而更容易辨路。童年与伙伴外出，临近家门时听见自家厨房的油锅声。"
    city["materials"][2] = "少年时，几个女生故意甩下一个同伴。第二天同伴说，她迷路后坐在街边，后来被父亲的一位同事带回家。这段遭遇来自同伴的转述，叙述者没有在场看见接送过程。"
    city["materials"][7] = "少年时，叙述者从城市边缘的货车站登车离家；那里没有站台，送行者与车上人伸手道别。叙述者最初对城市的认识与童年生活的小院相连。"
    city["material_scope"] = (
        "题材为回忆散文。素材中的私人经历是本任务的叙述设定，并非已经独立核实的史实。\n\n"
        "情绪与情感：呈现与亲人、旧生活和熟悉城市之间复杂的感受，包括忧虑与片刻安宁、亲近与迷失，以及成长和城市变化中的眷恋与失落。允许多种感受并存、含蓄表达，不要求逐字使用这些情绪名称。\n\n"
        "写作要求：保留素材中明确的经历、人物关系、时间和认知范围。允许借物抒情、比喻、留白及自由安排结构；不要求复现参照作品的具体物象、修辞或结尾。抒情意象不自动成为必须逐项满足的客观事实，也不免除对明确事件的忠实性要求。")
    travel = deepcopy(source[travel_id]["conditions"])
    travel["materials"][2] = "旅途所向是大庾岭。文章介绍它又称梅岭，位于广东江西交界，为两大水系的分水岭。"
    travel["materials"][4] = "当日乘摩托到浈江畔莲开净寺。文章介绍其明代创建、旧名莲社庵、后毁，于20世纪90年代由本焕发起重建。寺中是尼众，莲叶未开花，叙述者见尼众提水和浇花；离开时一位正在关门者向叙述者致意。"
    travel["material_scope"] = (
        "题材为旅行散文片段。素材中的私人经历是本任务的叙述设定，并非已经独立核实的史实。\n\n"
        "写作要求：围绕2018年5月的首日旅程展开，地理和寺史作为背景介绍。区分现场见闻与背景资料，不把寺庙历史写成旅行者的亲身经历。保留素材中的事件、关系和未知项，可自行安排结构、意象和节奏，不要求复刻原作措辞或结尾。")
    reasons = {
        city_id: {"review_note_summary": "评审认为部分段落以物象抒发感受，要求补充情绪与情感，避免把抒情载体当作严格事实。原答卷同时将正文范围标为有问题。",
                  "treatment": "补充情绪与情感要求；放宽具体物象的逐项复现，保留明确叙述的离家等经历。草案保留现有全文范围，范围意见仍待复核。",
                  "scope_needs_reconfirmation": True,
                  "source_evidence_paragraphs_zero_based": [8, 9, 10, 11, 12, 13, 14, 15, 28, 29, 30]},
        travel_id: {"review_note_summary": "评审选项为公平、范围完整，同时指出两条素材夹带了写作要求。",
                    "treatment": "素材第3、5条保留信息；叙述范围和区分亲历与背景资料的要求移至共同写作条件中的写作要求。",
                    "scope_needs_reconfirmation": False,
                    "source_evidence_paragraphs_zero_based": [16, 17, 19]}}
    rows = []
    for sid, conditions in ((city_id, city), (travel_id, travel)):
        old = source[sid]
        changed = [{"material": f"M{i+1}", "before": before, "after": after}
                   for i, (before, after) in enumerate(zip(old["conditions"]["materials"], conditions["materials"])) if before != after]
        serialized = json.dumps(conditions, ensure_ascii=False)
        if any(s in serialized for s in (old["author"], old["title"], old["source_url"], sid)):
            raise Invalid("Source identity leaked into the revised generator input")
        rows.append({"source_id": sid, "author": old["author"], "title": old["title"], "source_url": old["source_url"],
                     "parent_conditions_sha256": old["conditions_sha256"], "conditions_sha256": digest(conditions),
                     "reference_sha256": old["reference_sha256"], "reference_scope": old["recipe"],
                     "scope_change": "none_proposed", "length_change": False,
                     "status": "proposed_pending_reconfirmation", "human_approved": False,
                     "previous_material_scope": old["conditions"]["material_scope"],
                     "changed_materials": changed, "conditions": conditions, **reasons[sid]})
    return {"schema": "essay-expansion-conditions-revision/1", "revision": "conditions-002",
            "parent_catalog_sha256": digest(catalog), "based_on_review_sha256": report["private_original_sha256"],
            "author": "assistant_after_human_feedback", "status": "proposed_pending_reconfirmation",
            "records": rows, "unchanged_sources": [sid for sid in source if sid not in (city_id, travel_id)],
            "generation_status": "not_started_for_new_conditions",
            "required_new_generations_after_confirmation": 4,
            "old_generations_policy": "Keep all ten original drafts and scores under the old conditions. Regenerate the two affected works for both models after confirming the revised conditions and scope."}


def write_once_or_same(path: Path, value: dict):
    if path.exists():
        if read(path) != value:
            raise Invalid("An immutable revision/report already exists with different data; use a new version")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build(root: Path, receipt: dict):
    report = summary(root, receipt)
    proposal = propose(root, report)
    write_once_or_same(root / PUBLIC / "human-review-001.json", report)
    write_once_or_same(root / REVISION, proposal)
    for row in proposal["records"]:
        write_once_or_same(root / COLLECTION / "revisions/conditions-002" / row["source_id"] / "conditions.json", row["conditions"])
    payload = {"human_review": report, "proposal": proposal, "proposal_sha256": digest(proposal)}
    template = (root / "scripts/expansion-revision.template.html").read_text(encoding="utf-8")
    html = template.replace("__REVISION_DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    for target in (root / PUBLIC / "review-001.html", root / "private/essay-paired-004/review-001.html"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html, encoding="utf-8")
    return {"reviewers": 1, "reviewed_works": 5, "keep_conditions": 3, "proposed_revisions": 2,
            "proposal_sha256": digest(proposal), "page": str(root / "private/essay-paired-004/review-001.html")}


def validate_revision(root: Path, path: Path, proposal_path: Path = REVISION):
    data = read(path)
    proposal = read(root / proposal_path)
    fields(data, {"schema", "proposal_sha256", "kind", "reviewer", "items"}, {"exported_at"})
    if data["schema"] != "essay-expansion-revision-review/1" or data["proposal_sha256"] != digest(proposal) or data["kind"] != "final":
        raise Invalid("Expected final revision review for this exact proposal")
    if not isinstance(data["reviewer"], str) or not data["reviewer"].strip():
        raise Invalid("Reviewer code required")
    fields(data["items"], {r["source_id"] for r in proposal["records"]})
    for r in proposal["records"]:
        item = data["items"][r["source_id"]]
        fields(item, {"decision", "note"})
        if (not isinstance(item["decision"], str) or item["decision"] not in {"approve", "revise", "scope_change", "unsure"}
                or not isinstance(item["note"], str)):
            raise Invalid("Invalid revision decision or note")
        if item["decision"] == "scope_change" and not item["note"].strip():
            raise Invalid("A requested scope change needs the affected paragraph or boundary")
    return data
