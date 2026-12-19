"""Regenerate only the conditions and scope actually approved in a revision review."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

from . import essay_expansion as e, official_claude as cli
from .essay_data import present
from .essay_discriminator import frozen, immutable, stamp
from .essay_generator import (DRAFT_SYSTEM, EDIT_SYSTEM, draft_prompt, edit_prompt,
                              objective, distance, select_edit, replace_span)
from .io import Invalid, digest, read, sha256, write

RUN = Path("outputs/essay-paired-004-conditions-002-run-001")
PUBLIC = Path("validation/essay-paired-004/conditions-002-run-001")
CODE = e.CODE + ["src/turingbench/official_claude.py", "src/turingbench/essay_revision.py",
                 "scripts/run_essay_revision.py"]


def approved_records(proposal, review):
    if (review["schema"] != "essay-expansion-revision-review/1" or review["kind"] != "final"
            or review["proposal_sha256"] != digest(proposal)):
        raise Invalid("Expected final votes for this exact proposal")
    if set(review["items"]) != {r["source_id"] for r in proposal["records"]}:
        raise Invalid("Review does not cover the proposal")
    result = []
    for row in proposal["records"]:
        vote = review["items"][row["source_id"]]
        if vote["decision"] != "approve" or vote["note"].strip():
            continue
        if digest(row["conditions"]) != row["conditions_sha256"]:
            raise Invalid("Condition hash mismatch")
        result.append({"source_id": row["source_id"], "conditions": row["conditions"],
                       "conditions_sha256": row["conditions_sha256"], "reference_sha256": row["reference_sha256"],
                       "reference_scope": row["reference_scope"]})
    if not result:
        raise Invalid("No unqualified approvals; do not generate pending conditions")
    return result


def freeze(root, executable):
    run = e.private_path(root, root / RUN)
    if run.exists():
        raise Invalid("Run already frozen; use a new version")
    _, parent, _ = e.opened(root)
    report = read(root / "validation/essay-paired-004/human-review-002.json")
    proposal = read(root / e.COLLECTION / "revisions/conditions-002.json")
    review_path = root / "outputs/essay-paired-004/revision-reviews" / report["private_original_sha256"] / "original.json"
    if sha256(review_path) != report["private_original_sha256"]:
        raise Invalid("Actual review file changed")
    records = approved_records(proposal, read(review_path))
    if [r["source_id"] for r in records] != ["essay-004-nanxiong-day"]:
        raise Invalid("This bounded continuation is only for the approved travel work")
    version = subprocess.run([str(executable), "--version"], capture_output=True, text=True,
                             encoding="utf-8", timeout=15, check=True).stdout.strip()
    plan = {"schema": "essay-revision-run/1", "created_at": stamp(), "status": "development_pilot",
            "parent_plan_sha256": digest(parent), "proposal_sha256": digest(proposal),
            "approval_report_sha256": digest(report), "actual_review_sha256": sha256(review_path),
            "records_sha256": digest(records), "code_sha256": {p: sha256(root / p) for p in CODE},
            "providers": parent["providers"], "quality_provider": parent["quality_provider"],
            "quality_profile": parent["quality_profile"], "quality_system": parent["quality_system"],
            "quality": parent["quality"], "generation": parent["generation"],
            "families": ["deepseek", "claude"], "max_calls": 8, "max_generation_calls": 6,
            "max_quality_calls": 2, "output_token_ceiling": 49152, "network_retries": 0,
            "source_classifier_calls": 0, "formal_accepted": 0,
            "cli": {"host": "https://cf.api.fan", "model": "claude-sonnet-5-5",
                    "version": version, "executable_sha256": sha256(executable),
                    "temperature": "CLI_default_not_exposed", "max_output_tokens": 8192,
                    "max_budget_usd_per_invocation": .25, "cli_budget_ceiling_usd": .75,
                    "thinking": "disabled", "identity": "relay_reported_not_independently_attested"},
            "rules": ["One source, two families; no new independent source count.",
                      "Anonymous conditions only; no human reference, author, review, or prior drafts to G.",
                      "At most two local length edits per draft; no semantic feedback optimization.",
                      "Same Q profile as the prior run, not a calibrated quality gate.",
                      "Old votes, conditions, drafts and scores remain unchanged."]}
    run.mkdir(parents=True)
    for name, value in (("plan", plan), ("records", records), ("approval", report)):
        immutable(run / (name + ".json"), value)
    for name in CODE:
        path = run / "code" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((root / name).read_bytes())
    return {"plan_sha256": digest(plan), "works": 1, "generations": 2, "max_calls": 8}


def opened(root, executable=None):
    run = e.private_path(root, root / RUN)
    plan = frozen(run / "plan.json")
    if any(sha256(root / p) != h for p, h in plan["code_sha256"].items()):
        raise Invalid("Frozen code changed; replay with its recorded snapshot")
    if executable and sha256(executable) != plan["cli"]["executable_sha256"]:
        raise Invalid("CLI binary changed")
    frozen(run / "approval.json", plan["approval_report_sha256"])
    return run, plan, frozen(run / "records.json", plan["records_sha256"])


def generation_result(record, family, plan, invoke):
    conditions = record["conditions"]
    ident = record["source_id"] + "--" + family
    answer = invoke(ident + "-draft", DRAFT_SYSTEM, draft_prompt(conditions), False)
    ready = answer["status"] == "returned" if family == "claude" else e.completed(answer)
    text = present(answer["text"]) if ready else ""
    initial = objective(text, conditions, ready)
    edits = []
    if ready:
        for revision in range(1, plan["generation"]["max_length_edits"] + 1):
            if distance(text, conditions) == 0:
                break
            span = select_edit(text, conditions, revision)
            answer = invoke(ident + f"-edit-{revision}", EDIT_SYSTEM, edit_prompt(conditions, text, span), True)
            complete = answer["status"] == "returned" if family == "claude" else e.completed(answer)
            accepted = False
            if complete:
                candidate = replace_span(text, span, present(answer["text"]))
                if distance(candidate, conditions) < distance(text, conditions):
                    text, accepted = candidate, True
            edits.append({"revision": revision, "span": span, "accepted": accepted})
            if not complete:
                break
    return {"source_id": record["source_id"], "family": family, "conditions_sha256": record["conditions_sha256"],
            "status": "returned" if ready else "invalid", "text": text, "text_sha256": digest(text),
            "initial_objective": initial, "objective": objective(text, conditions, ready), "revisions": edits}


def generate(root, executable, credential):
    run, plan, records = opened(root, executable)
    env, secret = cli.environment(credential, plan["cli"]["host"])
    immutable(run / "generation-started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    def work(family):
        def invoke(ident, system, prompt, edit):
            if family == "claude":
                return cli.call(run, executable, env, secret, plan["cli"], ident, system, prompt)
            return e.call(run / "calls", ident, e.provider(plan, family), system, prompt,
                          max_tokens=plan["generation"]["edit_max_tokens" if edit else "max_tokens"],
                          temperature=plan["generation"]["temperature"])
        for record in records:
            result = generation_result(record, family, plan, invoke)
            immutable(run / "results" / (record["source_id"] + "--" + family + ".json"), result)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, plan["families"]))
    immutable(run / "generation-finished.json", {"at": stamp(), "items": 2})
    return {"items": 2}


def quality(root):
    run, plan, records = opened(root)
    frozen(run / "generation-finished.json")
    immutable(run / "quality-started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    for record in records:
        for family in plan["families"]:
            ident = record["source_id"] + "--" + family
            gen = frozen(run / "results" / (ident + ".json"))
            result = (e.checked(run / "quality/calls", ident, e.provider(plan, plan["quality_provider"]), plan,
                                record["conditions"], gen["text"]) if gen["status"] == "returned"
                      else {"status": "skipped_generation_failed"})
            immutable(run / "quality/results" / (ident + ".json"), result)
    immutable(run / "quality-finished.json", {"at": stamp(), "items": 2})
    return {"items": 2}


def report(root):
    run, plan, records = opened(root)
    frozen(run / "generation-finished.json")
    frozen(run / "quality-finished.json")
    expected_generation, expected_quality, rows, cards = set(), set(), [], []
    for record in records:
        for family in plan["families"]:
            ident = record["source_id"] + "--" + family
            def replay(name, system, prompt, edit):
                expected_generation.add(name + ".request.json")
                actual = frozen(run / "calls" / (name + ".request.json"))
                p = e.provider(plan, family)
                expected = cli.request(plan["cli"], system, prompt) if family == "claude" else {
                    "system": system, "prompt": prompt, "model": p.model, "host": urlsplit(p.base_url).hostname,
                    "temperature": plan["generation"]["temperature"],
                    "max_tokens": plan["generation"]["edit_max_tokens" if edit else "max_tokens"]}
                if actual != expected:
                    raise Invalid("Generation request differs from frozen anonymous inputs")
                return frozen(run / "calls" / (name + ".response.json"))
            reconstructed = generation_result(record, family, plan, replay)
            gen = frozen(run / "results" / (ident + ".json"))
            if reconstructed != gen:
                raise Invalid("Stored generation does not match replay")
            check = frozen(run / "quality/results" / (ident + ".json"))
            if gen["status"] == "returned":
                expected_quality.add(ident + ".request.json")
                request = frozen(run / "quality/calls" / (ident + ".request.json"))
                p = e.provider(plan, plan["quality_provider"])
                expected = {"system": plan["quality_system"], "prompt": e.q.prompt(record["conditions"], gen["text"]),
                            "model": p.model, "host": urlsplit(p.base_url).hostname, **plan["quality"]}
                if request != expected:
                    raise Invalid("Quality request changed")
                response = frozen(run / "quality/calls" / (ident + ".response.json"))
                if not e.completed(response):
                    parsed = {"status": "invalid", "error": response.get("error", "Incomplete model response")}
                else:
                    try:
                        parsed = {"status": "valid", "prediction": e.q.prediction(response["text"], record["conditions"], gen["text"])}
                    except Invalid as exc:
                        parsed = {"status": "invalid", "error": str(exc)}
                if parsed != check:
                    raise Invalid("Quality result differs from its original response")
            elif check != {"status": "skipped_generation_failed"}:
                raise Invalid("Failed generation cannot have a quality verdict")
            rows.append({"source_id": record["source_id"], "family": family, "conditions_sha256": record["conditions_sha256"],
                         "text_sha256": gen["text_sha256"], "generation_status": gen["status"],
                         "objective": gen["objective"], "initial_objective": gen["initial_objective"],
                         "length_edits": len(gen["revisions"]), "quality_protocol": check["status"],
                         "quality_verdict": check.get("prediction", {}).get("status"), "human_content_review": "pending"})
            cards.append(f'<article><h2>{escape(family)}</h2><p>{escape(str(gen["objective"]))}</p>'
                         f'<div class="text">{escape(gen["text"])}</div><details><summary>内容检查意见（机器初筛）</summary>'
                         f'<pre>{escape(json.dumps(check, ensure_ascii=False, indent=2))}</pre></details></article>')
    gen_calls = list((run / "calls").glob("*.request.json"))
    q_calls = list((run / "quality/calls").glob("*.request.json"))
    if {p.name for p in gen_calls} != expected_generation or {p.name for p in q_calls} != expected_quality:
        raise Invalid("Unexpected or missing calls")
    if len(gen_calls) > plan["max_generation_calls"] or len(q_calls) > plan["max_quality_calls"]:
        raise Invalid("Frozen budget exceeded")
    receipts = [frozen(p.with_name(p.name.replace(".request.json", ".response.json"))) for p in gen_calls + q_calls]
    result = {"schema": "essay-revision-report/1", "plan_sha256": digest(plan),
              "approval_report_sha256": plan["approval_report_sha256"], "proposal_sha256": plan["proposal_sha256"],
              "unique_source_works": 1, "additional_independent_sources": 0, "planned_generations": 2,
              "complete_generations": sum(r["generation_status"] == "returned" for r in rows),
              "generation_calls": len(gen_calls), "quality_calls": len(q_calls), "calls_recorded": len(gen_calls) + len(q_calls),
              "max_calls": plan["max_calls"], "quality_profile": plan["quality_profile"],
              "cli_list_price_estimate_usd": sum((r.get("receipt") or {}).get("total_cost_usd", 0) for r in receipts),
              "usage_receipts": [r.get("receipt", {}).get("usage", {}) for r in receipts if isinstance(r.get("receipt"), dict) and "usage" in r["receipt"]],
              "cli_usage_reported": [r["receipt"]["modelUsage"] for r in receipts if isinstance(r.get("receipt"), dict) and "modelUsage" in r["receipt"]],
              "rows": rows, "source_classifier_calls": 0, "blind_source_trials": 0, "formal_accepted": 0,
              "limitations": ["共同写作条件已确认；新生成正文尚未获得人审。", "Q 沿用历史开发配置，尚未校准，不证明内容无误或拟人提升。",
                              "Claude 身份由服务商报告；CLI 与 DeepSeek API 参数不完全一致。", "旧稿与新稿是同一来源的变体，不增加作者数或独立作品数。"]}
    write(root / PUBLIC / "report.json", result)
    conditions = escape(json.dumps(records[0]["conditions"], ensure_ascii=False, indent=2))
    html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>黑陶篇 · 修订条件后的两份生成稿</title><style>body{max-width:900px;margin:30px auto;padding:20px;font:17px/1.9 system-ui;background:#faf9f5;color:#27372d}article{padding:24px;border:1px solid #ccd7cd;margin:24px 0;background:#fff}.text,pre{white-space:pre-wrap;overflow-wrap:anywhere}pre{font:14px/1.7 system-ui}a{color:#28624d}</style><h1>黑陶篇：新条件下的两份生成稿</h1><p>这两份稿件按已认可的 conditions-002 独立生成。此页显示模型名称，只供内容查阅，不是来源盲评。机器意见是初筛，不能代替人审。</p><p><a href="review-002.html">返回王安忆篇条件确认页</a></p><details><summary>共同写作条件</summary><pre>' + conditions + '</pre></details>' + ''.join(cards) + '</html>'
    page = root / "private/essay-paired-004/nanxiong-conditions-002.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(html, encoding="utf-8")
    return {"complete_generations": result["complete_generations"], "calls_recorded": result["calls_recorded"],
            "rows": rows, "page": str(page)}
