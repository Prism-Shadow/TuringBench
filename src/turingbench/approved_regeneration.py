"""A reusable, bounded continuation for explicitly approved conditions and scope."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

from . import essay_expansion as e, official_claude as cli
from .essay_revision import CODE as LEGACY_CODE, approved_records, generation_result
from .expansion_intake import validate_revision, write_once_or_same
from .essay_discriminator import frozen, immutable, stamp
from .io import Invalid, digest, read, sha256

CODE = LEGACY_CODE + ["src/turingbench/expansion_intake.py", "src/turingbench/approved_regeneration.py",
                      "scripts/run_approved_regeneration.py"]
CODE_ROOT = Path(__file__).resolve().parents[2]


def approved_input(root, proposal_path, report_path):
    proposal, report = read(proposal_path), read(report_path)
    if report["proposal_sha256"] != digest(proposal):
        raise Invalid("Approval report belongs to different conditions")
    original = root / "outputs/essay-paired-004/revision-reviews" / report["private_original_sha256"] / "original.json"
    if sha256(original) != report["private_original_sha256"]:
        raise Invalid("Actual review file changed")
    review = validate_revision(root, original, proposal_path)
    records = approved_records(proposal, review)
    approved = {row["source_id"]: row for row in report["rows"] if row["conditions_and_scope_approved"]}
    if set(approved) != {row["source_id"] for row in records}:
        raise Invalid("Public approval summary disagrees with actual votes")
    for row in records:
        if any(approved[row["source_id"]][key] != row[key] for key in ("conditions_sha256", "reference_sha256")):
            raise Invalid("Approved content hash differs from the proposal")
    return proposal, report, records


def prepare(root, output, proposal_path, report_path, executable, max_calls):
    output = e.private_path(root, output)
    if output.exists():
        raise Invalid("Output already exists; do not overwrite or selectively retry")
    _, parent, _ = e.opened(root)
    proposal, report, records = approved_input(root, proposal_path, report_path)
    required = len(records) * 8
    if max_calls != required:
        raise Invalid(f"Explicit ceiling must be {required} calls for this approved set")
    version = subprocess.run([str(executable), "--version"], capture_output=True, text=True,
                             encoding="utf-8", timeout=15, check=True).stdout.strip()
    plan = {"schema": "approved-essay-regeneration/1", "created_at": stamp(), "status": "development_pilot",
            "parent_plan_sha256": digest(parent), "proposal_sha256": digest(proposal),
            "approval_report_sha256": digest(report), "actual_review_sha256": report["private_original_sha256"],
            "records_sha256": digest(records), "code_sha256": {p: sha256(CODE_ROOT / p) for p in CODE},
            "providers": parent["providers"], "quality_provider": parent["quality_provider"],
            "quality_profile": parent["quality_profile"], "quality_system": parent["quality_system"],
            "quality": parent["quality"], "generation": parent["generation"], "families": ["deepseek", "claude"],
            "max_calls": required, "max_generation_calls": len(records)*6, "max_quality_calls": len(records)*2,
            "output_token_ceiling": len(records)*49152, "network_retries": 0,
            "source_classifier_calls": 0, "formal_accepted": 0,
            "cli": {"host": "https://cf.api.fan", "model": "claude-sonnet-5-5", "version": version,
                    "executable_sha256": sha256(executable), "temperature": "CLI_default_not_exposed",
                    "max_output_tokens": 8192, "max_budget_usd_per_invocation": .25,
                    "cli_budget_ceiling_usd": .75*len(records), "thinking": "disabled",
                    "identity": "relay_reported_not_independently_attested"},
            "rules": ["Only actual unqualified approvals release generation.",
                      "No human original, author, previous drafts, or review comments sent to models.",
                      "At most two local length edits; no content-feedback retries or optimization.",
                      "Q remains a development diagnostic; no inferred human acceptance.",
                      "One source and all its variants remain one independent source."]}
    if plan["generation"]["max_length_edits"] != 2:
        raise Invalid("This budget assumes exactly two optional length edits")
    output.mkdir(parents=True)
    for name, value in (("plan", plan), ("records", records), ("approval", report)):
        immutable(output / (name + ".json"), value)
    for name in CODE:
        target = output / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((CODE_ROOT / name).read_bytes())
    return {"plan_sha256": digest(plan), "works": len(records), "max_calls": required}


def opened(root, output, executable=None):
    output = e.private_path(root, output)
    plan = frozen(output / "plan.json")
    if plan["schema"] != "approved-essay-regeneration/1":
        raise Invalid("Wrong continuation schema")
    if any(sha256(CODE_ROOT / p) != h for p, h in plan["code_sha256"].items()):
        raise Invalid("Code changed; use this run's archived runner with --root pointing to the repository")
    if executable and sha256(executable) != plan["cli"]["executable_sha256"]:
        raise Invalid("CLI executable changed after freezing")
    frozen(output / "approval.json", plan["approval_report_sha256"])
    return output, plan, frozen(output / "records.json", plan["records_sha256"])


def generate(root, output, executable, credential):
    output, plan, records = opened(root, output, executable)
    env, secret = cli.environment(credential, plan["cli"]["host"])
    immutable(output / "generation-started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    def work(family):
        def invoke(ident, system, prompt, edit):
            if family == "claude":
                return cli.call(output, executable, env, secret, plan["cli"], ident, system, prompt)
            return e.call(output / "calls", ident, e.provider(plan, family), system, prompt,
                          max_tokens=plan["generation"]["edit_max_tokens" if edit else "max_tokens"],
                          temperature=plan["generation"]["temperature"])
        for row in records:
            result = generation_result(row, family, plan, invoke)
            immutable(output / "results" / (row["source_id"] + "--" + family + ".json"), result)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, plan["families"]))
    immutable(output / "generation-finished.json", {"at": stamp(), "items": len(records)*2})
    return {"items": len(records)*2}


def quality(root, output):
    output, plan, records = opened(root, output)
    frozen(output / "generation-finished.json")
    immutable(output / "quality-started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    for row in records:
        for family in plan["families"]:
            ident = row["source_id"] + "--" + family
            gen = frozen(output / "results" / (ident + ".json"))
            check = (e.checked(output / "quality/calls", ident, e.provider(plan, plan["quality_provider"]), plan,
                               row["conditions"], gen["text"]) if gen["status"] == "returned"
                     else {"status": "skipped_generation_failed"})
            immutable(output / "quality/results" / (ident + ".json"), check)
    immutable(output / "quality-finished.json", {"at": stamp(), "items": len(records)*2})
    return {"items": len(records)*2}


def report(root, output, public_path=None):
    output, plan, records = opened(root, output)
    frozen(output / "generation-finished.json")
    frozen(output / "quality-finished.json")
    expected_g, expected_q, rows = set(), set(), []
    for row in records:
        for family in plan["families"]:
            ident = row["source_id"] + "--" + family
            def replay(name, system, prompt, edit):
                expected_g.add(name)
                request = frozen(output / "calls" / (name + ".request.json"))
                provider = e.provider(plan, family)
                expected = cli.request(plan["cli"], system, prompt) if family == "claude" else {
                    "system": system, "prompt": prompt, "model": provider.model,
                    "host": urlsplit(provider.base_url).hostname, "temperature": plan["generation"]["temperature"],
                    "max_tokens": plan["generation"]["edit_max_tokens" if edit else "max_tokens"]}
                if request != expected:
                    raise Invalid("Generation request differs from frozen anonymous input")
                return frozen(output / "calls" / (name + ".response.json"))
            gen = frozen(output / "results" / (ident + ".json"))
            if generation_result(row, family, plan, replay) != gen:
                raise Invalid("Generation cannot be replayed from its recorded calls")
            check = frozen(output / "quality/results" / (ident + ".json"))
            if gen["status"] == "returned":
                expected_q.add(ident)
                request = frozen(output / "quality/calls" / (ident + ".request.json"))
                provider = e.provider(plan, plan["quality_provider"])
                expected = {"system": plan["quality_system"], "prompt": e.q.prompt(row["conditions"], gen["text"]),
                            "model": provider.model, "host": urlsplit(provider.base_url).hostname, **plan["quality"]}
                if request != expected:
                    raise Invalid("Quality request differs from frozen conditions and generated text")
                response = frozen(output / "quality/calls" / (ident + ".response.json"))
                if not e.completed(response):
                    parsed = {"status": "invalid", "error": response.get("error", "Incomplete model response")}
                else:
                    try:
                        parsed = {"status": "valid", "prediction": e.q.prediction(response["text"], row["conditions"], gen["text"])}
                    except Invalid as exc:
                        parsed = {"status": "invalid", "error": str(exc)}
                if check != parsed:
                    raise Invalid("Quality result differs from recorded response")
            elif check != {"status": "skipped_generation_failed"}:
                raise Invalid("A failed generation cannot have a quality verdict")
            rows.append({"source_id": row["source_id"], "family": family, "conditions_sha256": row["conditions_sha256"],
                         "text_sha256": gen["text_sha256"], "generation_status": gen["status"],
                         "initial_objective": gen["initial_objective"], "objective": gen["objective"],
                         "length_edits": len(gen["revisions"]), "quality_protocol": check["status"],
                         "quality_verdict": check.get("prediction", {}).get("status"), "human_content_review": "pending"})
    receipts = []
    for folder, expected in ((output / "calls", expected_g), (output / "quality/calls", expected_q)):
        for suffix in ("request", "response"):
            actual = {p.name.removesuffix(f".{suffix}.json") for p in folder.glob(f"*.{suffix}.json")}
            if actual != expected:
                raise Invalid("Missing or unexpected request/response artifacts")
        receipts.extend(frozen(folder / (ident + ".response.json")) for ident in sorted(expected))
    if len(expected_g) > plan["max_generation_calls"] or len(expected_q) > plan["max_quality_calls"]:
        raise Invalid("Frozen call ceiling exceeded")
    result = {"schema": "approved-essay-regeneration-report/1", "plan_sha256": digest(plan),
              "approval_report_sha256": plan["approval_report_sha256"], "proposal_sha256": plan["proposal_sha256"],
              "unique_source_works": len(records), "additional_independent_sources": 0, "planned_generations": len(rows),
              "complete_generations": sum(r["generation_status"] == "returned" for r in rows),
              "generation_calls": len(expected_g), "quality_calls": len(expected_q),
              "calls_recorded": len(expected_g)+len(expected_q), "max_calls": plan["max_calls"],
              "quality_profile": plan["quality_profile"],
              "cli_list_price_estimate_usd": sum(r["receipt"].get("total_cost_usd", 0) for r in receipts if isinstance(r.get("receipt"), dict)),
              "usage_reported": [{k: r["receipt"][k] for k in ("model", "usage", "modelUsage") if k in r["receipt"]}
                                 for r in receipts if isinstance(r.get("receipt"), dict)],
              "rows": rows, "source_classifier_calls": 0, "blind_source_trials": 0, "formal_accepted": 0,
              "limitations": ["条件与范围认可不等于新稿人工验收。", "Q 未校准，不代表内容完全正确或人机判别成绩。",
                              "Claude 身份由服务商报告；CLI 与 API 参数不完全相同。", "同一来源的新稿不增加独立作品数。"]}
    if public_path:
        if not public_path.resolve().is_relative_to(root.resolve() / "validation"):
            raise Invalid("Public summary must stay under validation/")
        write_once_or_same(public_path, result)
    return result
