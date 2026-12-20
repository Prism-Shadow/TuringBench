"""A bounded source-first expansion pilot. Historical runs and Q contracts stay intact."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import essay_fact_check as q
from .essay_data import bounds, extract, present
from .essay_discriminator import frozen, immutable, stamp
from .essay_generator import (DRAFT_SYSTEM, EDIT_SYSTEM, draft_prompt, edit_prompt,
                              objective, distance, select_edit, replace_span)
from .io import Invalid, digest, read, sha256, write
from .model_api import Provider, complete

COLLECTION = Path("03_curation/collections/essay-paired-004")
RUN = Path("outputs/essay-paired-004")
PROFILE = """\n本次是 Q v3 的 expansion-004 开发提示词配置，不替换历史版本。
检查否定、未知和推测的边界。材料说从未走过、尚未知道、仅为猜测时，正文新增一段对话来揭晓原因、改变否定或确认猜测，仍是改变关键事实，不能因它在正文中自圆其说就放行。从食物或单个例子推断地区主要作物、人口或普遍因果是新的实质断言。正文别处的矛盾不会因某句正确而消失。
允许不改变核心事实的感官、轻微动作和文化举例。作者的回忆、评价及拟人化想象不自动成为独立史实。显式标为猜想的狗心理与亲见主人弃狗要区分。输入若标明作品是片段，不因没有整篇文章的起承转合就报错；必要衔接不清可标 uncertain。
严格保持三个顶层字段 checks、watch、other。checks 对象必须先闭合，再写 watch。每个数组成员之间必须有逗号。不得把 watch、other 放进 checks。没有待核句时 watch 为 {}；仍须阅读全文，把其他实质问题写入 other。不修复输入素材，也不猜原作出处。只给结构化判断和简短证据说明。"""
SYSTEM = q.SYSTEM + PROFILE
CODE = ["src/turingbench/essay_expansion.py", "src/turingbench/essay_fact_check.py",
        "src/turingbench/essay_quality.py", "src/turingbench/essay_generator.py",
        "src/turingbench/essay_data.py", "src/turingbench/essay_discriminator.py",
        "src/turingbench/io.py", "src/turingbench/model_api.py", "src/turingbench/__init__.py"]


def private_path(root, path):
    path = path.resolve()
    if not any(path.is_relative_to(root.resolve() / d) for d in ("outputs", "private")):
        raise Invalid("Full text and review artifacts must stay in outputs/ or private/")
    return path


def collect(root, cache):
    spec = read(root / COLLECTION / "sources.json")
    records, refs, authors = [], {}, set()
    prior = set()
    for p in (root / "02_questions").rglob("record.json"):
        source = read(p).get("source", {})
        if isinstance(source, dict) and isinstance(source.get("author"), str):
            prior.add(source["author"])
    for r in spec["records"]:
        if r["author"] in authors or r["author"] in prior:
            raise Invalid("Expansion author overlaps prior sources or another new item")
        authors.add(r["author"])
        raw = (cache / (r["cache"] + ".html")).read_bytes()
        recipe = {"page_selector": ".end_article", "paragraph_start_zero_based": r["start"],
                  "paragraph_stop_exclusive": r["stop"]}
        original = extract(raw, recipe)
        text = present(original)
        length = bounds(text)
        for material, ps in r["materials"]:
            if not material or not ps or any(type(i) is not int or not r["start"] <= i < r["stop"] for i in ps):
                raise Invalid("Material lacks an in-scope source paragraph")
        conditions = {"instruction": "依据共同写作条件独立写中文散文，只输出正文，不加标题、署名或写作说明。",
            "narrative_period": r["period"], "point_of_view": r["pov"],
            "materials": [m[0] for m in r["materials"]],
            "material_scope": "题材为" + r["genre"] + "。私人经历仅为本任务叙述设定。保留素材的事件、关系、未知项及判断范围；可自行安排结构、意象和节奏，不要求复刻原作措辞或结尾。",
            "length": {k: length[k] for k in ("metric", "minimum", "maximum")}}
        serialized = json.dumps(conditions, ensure_ascii=False)
        if any(s in serialized for s in (r["author"], r["title"], r["url"], r["id"])):
            raise Invalid("Primary author/title/source leaked into generation conditions")
        refs[r["id"]] = text
        records.append({"id": r["id"], "author": r["author"], "title": r["title"],
            "source_url": r["url"], "publication": r["publication"], "publication_date": r["date"],
            "corroboration": r.get("corroboration"), "scope": r["scope"], "recipe": recipe,
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "reference_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "length": length, "conditions": conditions, "conditions_sha256": digest(conditions),
            "material_evidence": [{"material": f"M{i+1}", "source_paragraphs_zero_based": ps}
                                  for i, (_, ps) in enumerate(r["materials"])],
            "familiarity_screening": {"date": spec["curated_on"], "query": r["screen"], "finding": r["screen_note"]},
            "human_source_evidence": "具名期刊或作家网作品，2022年前发表；私人经历没有独立事实核验。",
            "status": "candidate_pending_human_review", "split": "development"})
    if len(records) != 5:
        raise Invalid("This pilot is frozen to five independent author groups")
    return {"schema": "essay-expansion-catalog/1", "collection": "essay-paired-004",
            "date": spec["curated_on"], "records": records,
            "counts": {"sources": 5, "author_groups": 5, "human_reviewed": 0, "accepted": 0}}, refs


def build(root, cache):
    catalog, _ = collect(root, cache)
    write(root / COLLECTION / "catalog.json", catalog)
    for r in catalog["records"]:
        folder = root / "02_questions/writing/personal-essay/public" / r["id"]
        write(folder / "conditions.json", r["conditions"])
        (folder / "prompt.md").write_text("# 生成任务提示词\n\n" + draft_prompt(r["conditions"]) + "\n", encoding="utf-8")
    return catalog


def load_credential(path):
    """Only the explicitly supplied, labeled Claude key; never search other credentials."""
    content = path.read_text(encoding="utf-8-sig")
    matches = re.findall(r"(?im)^claude\s*[:：]\s*(sk-[A-Za-z0-9_-]+)\s*$", content)
    if len(matches) != 1:
        raise Invalid("Expected exactly one labeled Claude credential in the supplied file")
    os.environ["TURINGBENCH_SECOND_KEY"] = matches[0]


def freeze(root, cache, secondary_model, secondary_base):
    run = private_path(root, root / RUN)
    if run.exists():
        raise Invalid("Pilot already frozen; use its artifacts, never overwrite a run")
    catalog, refs = collect(root, cache)
    public = read(root / COLLECTION / "catalog.json")
    if digest(catalog) != digest(public):
        raise Invalid("Build catalog first; source contents or conditions changed")
    primary = Provider.from_env()
    if not primary.model.startswith("deepseek-") or not secondary_model.startswith("claude-"):
        raise Invalid("This pilot requires explicitly different DeepSeek and Claude families")
    if secondary_base != "https://cf.api.fan":
        raise Invalid("Verify a new gateway before configuring it for this pilot")
    providers = {
        "deepseek": {"protocol": primary.protocol, "base_url": primary.base_url, "key_env": primary.key_env,
                     "model": primary.model, "family": "deepseek", "identity": "provider_reported"},
        "claude": {"protocol": "anthropic", "base_url": secondary_base, "key_env": "TURINGBENCH_SECOND_KEY",
                   "model": secondary_model, "family": "claude", "identity": "relay_reported_not_independently_attested"}}
    controls = read(root / COLLECTION / "controls.json")
    items = controls["items"]
    if (len(items) != 12 or len({r["id"] for r in items}) != 12
            or sum(r["expected"] == "pass" for r in items) != 6
            or sum(r["expected"] == "defect" for r in items) != 6):
        raise Invalid("Expected exactly six positive and six negative development controls")
    plan = {"schema": "essay-expansion-plan/1", "created_at": stamp(), "status": "development_pilot",
            "catalog_sha256": digest(catalog), "controls_sha256": digest(controls),
            "references_sha256": digest(refs),
            "providers": providers, "quality_provider": "deepseek", "quality_profile": "Q-v3-expansion-004",
            "quality_system": SYSTEM, "code_sha256": {p: sha256(root / p) for p in CODE},
            "max_calls": 57, "calls_by_group": {"controls": 12, "generation_including_edits": 30, "quality": 15},
            "output_token_ceiling": 274432,
            "generation": {"temperature": .7, "max_tokens": 8192, "max_length_edits": 2, "edit_max_tokens": 4096},
            "quality": {"temperature": 0, "max_tokens": 4096}, "network_retries": 0,
            "retries_after_invalid_json": 0, "source_classifier_calls": 0,
            "human_review_status": "pending", "formal_discriminator_validated": False,
            "rules": ["Source/Q checks are provisional; no human acceptance inferred.",
                      "All failures remain in denominators; no best-of selection.",
                      "Length repairs are bounded and logged; no semantic-feedback revision this round.",
                      "Old human votes are development guidance; none are fresh test votes.",
                      "Second model identity is reported by the relay, not independently attested."]}
    run.mkdir(parents=True)
    immutable(run / "plan.json", plan)
    immutable(run / "catalog.json", catalog)
    immutable(run / "references.json", refs)
    immutable(run / "controls.json", controls)
    for p in CODE:
        target = run / "code" / p
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / p).read_bytes())
    return {"plan_sha256": digest(plan), "max_calls": plan["max_calls"], "families": list(providers)}


def opened(root):
    run = private_path(root, root / RUN)
    plan = frozen(run / "plan.json")
    if any(sha256(root / p) != h for p, h in plan["code_sha256"].items()):
        raise Invalid("Frozen pilot code changed; replay with its archived code or version a new experiment")
    catalog = frozen(run / "catalog.json", plan["catalog_sha256"])
    return run, plan, catalog


def provider(plan, slot):
    p = plan["providers"][slot]
    return Provider(**{k: p[k] for k in ("protocol", "base_url", "key_env", "model")})


def call(folder, name, p, system, prompt, *, max_tokens, temperature):
    request = {"system": system, "prompt": prompt, "model": p.model, "host": urlsplit(p.base_url).hostname,
               "max_tokens": max_tokens, "temperature": temperature}
    immutable(folder / (name + ".request.json"), request)
    thinking = "disabled" if p.protocol == "anthropic" and urlsplit(p.base_url).hostname == "api.deepseek.com" else None
    try:
        text, receipt = complete(p, prompt, system=system, max_tokens=max_tokens,
                                 temperature=temperature, thinking=thinking)
        row = {"text": text, "receipt": receipt, "status": "returned"}
    except Invalid as exc:
        row = {"text": None, "receipt": None, "status": "error", "error": str(exc)}
    immutable(folder / (name + ".response.json"), row)
    return row


def completed(response):
    return response["status"] == "returned" and response["receipt"]["stop_reason"] in ("end_turn", "stop")


def checked(folder, name, p, plan, conditions, text):
    response = call(folder, name, p, plan["quality_system"], q.prompt(conditions, text), **plan["quality"])
    if not completed(response):
        return {"status": "invalid", "error": response.get("error", "Incomplete model response")}
    try:
        result = q.prediction(response["text"], conditions, text)
        return {"status": "valid", "prediction": result}
    except Invalid as exc:
        return {"status": "invalid", "error": str(exc)}


def run_part(root, part):
    run, plan, catalog = opened(root)
    if part not in ("controls", "generation", "quality"):
        raise Invalid("Unknown pilot part")
    folder = run / part
    folder.mkdir(exist_ok=False)
    immutable(folder / "started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    p = provider(plan, plan["quality_provider"])
    records = catalog["records"]
    if part == "controls":
        items = frozen(run / "controls.json", plan["controls_sha256"])["items"]
        def work(item):
            result = checked(folder / "calls", item["id"], p, plan, item["conditions"], item["text"])
            result.update(id=item["id"], expected=item["expected"],
                          correct=result.get("prediction", {}).get("status") == item["expected"])
            immutable(folder / "results" / (item["id"] + ".json"), result)
        jobs = items
    elif part == "generation":
        jobs = [(r, slot) for r in records for slot in plan["providers"]]
        def work(job):
            r, slot = job
            ident = r["id"] + "--" + slot
            gp = provider(plan, slot)
            config = plan["generation"]
            response = call(folder / "calls", ident + "-draft", gp, DRAFT_SYSTEM,
                            draft_prompt(r["conditions"]), max_tokens=config["max_tokens"], temperature=config["temperature"])
            text = present(response["text"]) if response["text"] else ""
            initial = objective(text, r["conditions"], completed(response))
            revisions = []
            ready = completed(response)
            if ready:
                for revision in range(1, config["max_length_edits"] + 1):
                    if distance(text, r["conditions"]) == 0:
                        break
                    span = select_edit(text, r["conditions"], revision)
                    edit = call(folder / "calls", ident + f"-edit-{revision}", gp, EDIT_SYSTEM,
                                edit_prompt(r["conditions"], text, span), max_tokens=config["edit_max_tokens"],
                                temperature=config["temperature"])
                    accepted = False
                    if completed(edit):
                        candidate = replace_span(text, span, present(edit["text"]))
                        if distance(candidate, r["conditions"]) < distance(text, r["conditions"]):
                            text, accepted = candidate, True
                    revisions.append({"revision": revision, "span": span, "accepted": accepted})
                    if not completed(edit):
                        break
            result = {"id": ident, "source_id": r["id"], "family": slot, "text": text,
                      "initial_objective": initial, "objective": objective(text, r["conditions"], ready),
                      "revisions": revisions, "conditions_sha256": r["conditions_sha256"],
                      "status": "returned" if ready else "invalid"}
            immutable(folder / "results" / (ident + ".json"), result)
    else:
        frozen(run / "generation/finished.json")
        refs = frozen(run / "references.json", plan["references_sha256"])
        jobs = []
        for r in records:
            jobs.append((r, r["id"] + "--human", refs[r["id"]]))
            for slot in plan["providers"]:
                ident = r["id"] + "--" + slot
                gen = frozen(run / "generation/results" / (ident + ".json"))
                jobs.append((r, ident, gen["text"] if gen["status"] == "returned" else None))
        def work(job):
            r, ident, text = job
            result = checked(folder / "calls", ident, p, plan, r["conditions"], text) if text else {
                "status": "skipped_generation_failed"}
            result.update(id=ident, source_id=r["id"], conditions_sha256=r["conditions_sha256"])
            immutable(folder / "results" / (ident + ".json"), result)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, jobs))
    immutable(folder / "finished.json", {"items": len(jobs), "at": stamp()})
    return {"part": part, "items": len(jobs)}


def report(root):
    run, plan, catalog = opened(root)
    rows = []
    for r in catalog["records"]:
        row = {"source_id": r["id"], "author": r["author"], "title": r["title"], "models": {}}
        for slot in ("human", *plan["providers"]):
            ident = r["id"] + "--" + slot
            result = {}
            if slot != "human":
                path = run / "generation/results" / (ident + ".json")
                if path.exists():
                    gen = frozen(path)
                    result.update(generation_status=gen["status"], objective=gen["objective"],
                                  length_edits=len(gen["revisions"]))
            path = run / "quality/results" / (ident + ".json")
            if path.exists():
                check = frozen(path)
                result["quality_protocol"] = check["status"]
                result["quality_verdict"] = check.get("prediction", {}).get("status")
            row["models"][slot] = result
        rows.append(row)
    controls = [frozen(p) for p in sorted((run / "controls/results").glob("*.json"))]
    receipts = [frozen(p) for p in sorted(run.glob("*/calls/*.response.json"))]
    calls = len(list(run.glob("*/calls/*.request.json")))
    if calls > plan["max_calls"]:
        raise Invalid("Recorded calls exceed the frozen ceiling")
    usage = {}
    for r in receipts:
        for key, value in (r.get("receipt") or {}).get("usage", {}).items():
            if type(value) is int:
                usage[key] = usage.get(key, 0) + value
    result = {"schema": "essay-expansion-report/1", "plan_sha256": digest(plan),
              "catalog_sha256": plan["catalog_sha256"], "sources": 5, "author_groups": 5,
              "candidate_model_families": 2, "human_reviewed": 0, "accepted": 0,
              "providers": {k: {"model": p["model"], "host": urlsplit(p["base_url"]).hostname,
                                  "identity": p["identity"]} for k, p in plan["providers"].items()},
              "controls": {"planned": 12, "returned": len(controls),
                           "valid": sum(r["status"] == "valid" for r in controls),
                           "correct": sum(r["correct"] for r in controls),
                           "label_origin": "assistant_authored_development_controls"},
              "calls_recorded": calls, "usage_reported": usage, "cost_usd": None, "rows": rows,
              "limitations": ["候选作品尚待真人审核；Q 通过不等于正式接受。",
                  "Q 使用 DeepSeek，可能存在同家模型偏好；不能由此证明生成模型的优劣。",
                  "本轮没有运行或认证来源判别器，也没有得出 RSI 提升结论。",
                  "Claude 身份由中转站返回，未独立验证其底层模型。",
                  "对照句的正确率不是独立人工标注测试集上的准确率。"]}
    write(root / "validation/essay-paired-004/report.json", result)
    return result


def balanced_assignment(source_ids, families=("deepseek", "claude")):
    """Four packs: each model/work twice, each side once; one version/work/reader."""
    if len(set(source_ids)) != len(source_ids) or len(families) != 2 or families[0] == families[1]:
        raise Invalid("Need distinct sources and two different model families")
    return [{"pack": f"reviewer-{n+1}", "pairs": [
        {"source_id": source, "family": families[(i + n) % 2],
         "human_side": "A" if (i + n // 2) % 2 == 0 else "B"}
        for i, source in enumerate(source_ids)]} for n in range(4)]


def review_page(root, output):
    output = private_path(root, output)
    catalog = read(root / COLLECTION / "catalog.json")
    version = digest(catalog)
    report_path = root / "validation/essay-paired-004/report.json"
    payload = {"catalog": catalog, "catalog_sha256": version,
               "report": read(report_path) if report_path.exists() else None}
    template = (root / "scripts/expansion-review.template.html").read_text(encoding="utf-8")
    html = template.replace("__REVIEW_DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return {"page": str(output), "catalog_sha256": version}


def validate_review(root, path):
    review = read(path)
    catalog = read(root / COLLECTION / "catalog.json")
    if review.get("schema") != "essay-expansion-review/1" or review.get("catalog_sha256") != digest(catalog):
        raise Invalid("Review format or source/conditions version mismatch")
    if review.get("kind") != "final" or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise Invalid("Only an identified final export may be received")
    values = {"quality": {"good", "issue", "unsure"}, "familiarity": {"unseen", "seen", "unsure"},
              "fairness": {"fair", "revise", "unsure"}, "scope": {"complete", "issue", "unsure"}}
    items = review.get("items")
    expected = {r["id"] for r in catalog["records"]}
    if not isinstance(items, dict) or set(items) != expected:
        raise Invalid("Review must contain exactly this batch's five work IDs")
    for item in items.values():
        if not isinstance(item, dict) or set(item) != set(values) | {"note"}:
            raise Invalid("Unexpected review fields")
        if any(not isinstance(item[k], str) or item[k] not in allowed for k, allowed in values.items()) or not isinstance(item["note"], str):
            raise Invalid("Every review choice must be explicit; notes must be text")
    return review
