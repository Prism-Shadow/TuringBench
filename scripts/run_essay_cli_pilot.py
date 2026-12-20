"""Versioned official-CLI continuation after a gateway rejected raw API access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import essay_expansion as e
from turingbench.essay_discriminator import frozen, immutable, stamp
from turingbench.essay_generator import (DRAFT_SYSTEM, EDIT_SYSTEM, draft_prompt, edit_prompt,
                                       objective, distance, select_edit, replace_span)
from turingbench.essay_data import present
from turingbench.io import Invalid, digest, read, sha256, write

RUN = ROOT / "outputs/essay-paired-004-claude-cli-001"
SCRIPT = Path(__file__).resolve()


def freeze(executable):
    _, parent, catalog = e.opened(ROOT)
    if RUN.exists():
        raise Invalid("CLI continuation already frozen; do not overwrite")
    version = subprocess.run([str(executable), "--version"], capture_output=True,
                             text=True, encoding="utf-8", timeout=15, check=True).stdout.strip()
    plan = {"schema": "essay-cli-pilot/1", "created_at": stamp(), "parent_plan_sha256": digest(parent),
            "catalog_sha256": digest(catalog), "script_sha256": sha256(SCRIPT),
            "executable_sha256": sha256(executable), "cli_version": version,
            "host": "https://cf.api.fan", "model": "claude-sonnet-5-5",
            "cause": "Raw Messages API rejected with official-Claude-CLI-only HTTP 403; earlier failures retained.",
            "max_cli_invocations": 15, "max_quality_calls": 5, "max_length_edits": 2,
            "max_output_tokens": 8192, "max_budget_usd_per_invocation": .25,
            "cli_budget_ceiling_usd": 3.75, "network_retries": 0,
            "temperature": "CLI_default_not_exposed", "thinking": "disabled",
            "isolation": ["bare", "no tools", "no skills", "no MCP", "no session persistence", "empty working directory"],
            "identity": "relay_reported_not_independently_attested",
            "quality_profile": parent["quality_profile"], "formal_accepted": 0}
    RUN.mkdir(parents=True)
    immutable(RUN / "plan.json", plan)
    (RUN / "runner.py").write_bytes(SCRIPT.read_bytes())
    return {"plan_sha256": digest(plan), "model": plan["model"], "max_cli_invocations": 15}


def opened(executable=None):
    _, parent, catalog = e.opened(ROOT)
    plan = frozen(RUN / "plan.json")
    if digest(parent) != plan["parent_plan_sha256"] or digest(catalog) != plan["catalog_sha256"] or sha256(SCRIPT) != plan["script_sha256"]:
        raise Invalid("Continuation inputs changed after freeze")
    if executable and sha256(executable) != plan["executable_sha256"]:
        raise Invalid("CLI binary changed after freeze")
    return plan, parent, catalog


def cli_env(credential):
    content = credential.read_text(encoding="utf-8-sig")
    matches = re.findall(r"(?im)^claude\s*[:：]\s*(sk-[A-Za-z0-9_-]+)\s*$", content)
    if len(matches) != 1:
        raise Invalid("Expected one explicitly labeled Claude key")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE_"))}
    env.update(ANTHROPIC_API_KEY=matches[0], ANTHROPIC_BASE_URL="https://cf.api.fan",
               CLAUDE_CODE_MAX_RETRIES="0", CLAUDE_CODE_MAX_OUTPUT_TOKENS="8192",
               CLAUDE_CODE_DISABLE_THINKING="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    return env, matches[0]


def cli_call(executable, env, secret, plan, ident, system, prompt):
    folder = RUN / "calls"
    immutable(folder / (ident + ".request.json"), {"system": system, "prompt": prompt,
              "model": plan["model"], "max_output_tokens": plan["max_output_tokens"],
              "max_budget_usd": plan["max_budget_usd_per_invocation"], "temperature": plan["temperature"]})
    scratch = RUN / "isolated" / ident
    scratch.mkdir(parents=True, exist_ok=False)
    args = [str(executable), "--bare", "--print", "--tools", "", "--disable-slash-commands",
            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
            "--output-format", "json", "--model", plan["model"], "--max-budget-usd", ".25",
            "--system-prompt", system]
    start = time.monotonic()
    try:
        child = subprocess.run(args, input=prompt, text=True, encoding="utf-8", capture_output=True,
                               env=env, cwd=scratch, timeout=180,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if secret in child.stdout or secret in child.stderr:
            raise Invalid("Credential echoed; CLI output discarded")
        # Raw stderr is not published or echoed; the official client's JSON is retained privately.
        value = json.loads(child.stdout)
        ok = (child.returncode == 0 and value.get("subtype") == "success" and not value.get("is_error")
              and value.get("num_turns") == 1 and isinstance(value.get("result"), str) and bool(value["result"].strip()))
        row = {"status": "returned" if ok else "invalid", "text": value.get("result") if ok else None,
               "exit_code": child.returncode, "duration_ms": round((time.monotonic()-start)*1000),
               "receipt": value, "cost_basis": "CLI list-price estimate; gateway invoice may differ"}
    except (subprocess.TimeoutExpired, ValueError, Invalid) as exc:
        row = {"status": "invalid", "text": None, "error": type(exc).__name__,
               "duration_ms": round((time.monotonic()-start)*1000)}
    immutable(folder / (ident + ".response.json"), row)
    return row


def generate(executable, credential):
    plan, _, catalog = opened(executable)
    env, secret = cli_env(credential)
    immutable(RUN / "started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    def work(r):
        ident = r["id"]
        answer = cli_call(executable, env, secret, plan, ident + "-draft", DRAFT_SYSTEM, draft_prompt(r["conditions"]))
        ready = answer["status"] == "returned"
        text = present(answer["text"]) if ready else ""
        initial = objective(text, r["conditions"], ready)
        edits = []
        if ready:
            for revision in range(1, 3):
                if distance(text, r["conditions"]) == 0:
                    break
                span = select_edit(text, r["conditions"], revision)
                answer = cli_call(executable, env, secret, plan, ident + f"-edit-{revision}", EDIT_SYSTEM,
                                  edit_prompt(r["conditions"], text, span))
                accepted = False
                if answer["status"] == "returned":
                    candidate = replace_span(text, span, present(answer["text"]))
                    if distance(candidate, r["conditions"]) < distance(text, r["conditions"]):
                        text, accepted = candidate, True
                edits.append({"revision": revision, "span": span, "accepted": accepted})
                if answer["status"] != "returned":
                    break
        immutable(RUN / "results" / (ident + ".json"), {"source_id": ident, "family": "claude",
                  "status": "returned" if ready else "invalid", "text": text,
                  "objective": objective(text, r["conditions"], ready), "initial_objective": initial,
                  "revisions": edits, "conditions_sha256": r["conditions_sha256"]})
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, catalog["records"]))
    immutable(RUN / "finished.json", {"at": stamp(), "items": 5})
    return {"items": 5}


def quality():
    plan, parent, catalog = opened()
    frozen(RUN / "finished.json")
    immutable(RUN / "quality/started.json", {"at": stamp(), "plan_sha256": digest(plan)})
    p = e.provider(parent, parent["quality_provider"])
    def work(r):
        gen = frozen(RUN / "results" / (r["id"] + ".json"))
        result = e.checked(RUN / "quality/calls", r["id"], p, parent, r["conditions"], gen["text"]) if gen["status"] == "returned" else {"status": "skipped_generation_failed"}
        immutable(RUN / "quality/results" / (r["id"] + ".json"), result)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, catalog["records"]))
    immutable(RUN / "quality/finished.json", {"at": stamp(), "items": 5})
    return {"items": 5}


def report():
    plan, _, catalog = opened()
    original = read(ROOT / "validation/essay-paired-004/report.json")
    result = deepcopy(original)
    result["schema"] = "essay-expansion-combined-report/1"
    result["base_report_sha256"] = digest(original)
    result["cli_continuation_plan_sha256"] = digest(plan)
    result["original_claude_api_failures"] = 5
    result["providers"]["claude"]["transport"] = "official_CLI_" + plan["cli_version"]
    result["limitations"].append("Claude 通过官方 CLI，DeepSeek 通过 API；CLI 未暴露温度，不能视作完全相同的推理参数。")
    for row in result["rows"]:
        ident = row["source_id"]
        gen = frozen(RUN / "results" / (ident + ".json"))
        check = frozen(RUN / "quality/results" / (ident + ".json"))
        row["models"]["claude"] = {"generation_status": gen["status"], "objective": gen["objective"],
            "length_edits": len(gen["revisions"]), "quality_protocol": check["status"],
            "quality_verdict": check.get("prediction", {}).get("status"), "run": RUN.name}
    calls = list((RUN / "calls").glob("*.request.json"))
    qcalls = list((RUN / "quality/calls").glob("*.request.json"))
    if len(calls) > 15 or len(qcalls) > 5:
        raise Invalid("Continuation exceeded frozen call bounds")
    receipts = [frozen(p) for p in (RUN / "calls").glob("*.response.json")]
    result["cli_calls_recorded"] = len(calls)
    result["cli_quality_calls_recorded"] = len(qcalls)
    result["calls_recorded"] += len(calls) + len(qcalls)
    result["cli_list_price_estimate_usd"] = sum(r.get("receipt", {}).get("total_cost_usd", 0) for r in receipts)
    result["cli_usage_reported"] = [r.get("receipt", {}).get("modelUsage", {}) for r in receipts]
    result["complete_generations"] = sum(m.get("generation_status") == "returned"
        for row in result["rows"] for k, m in row["models"].items() if k != "human")
    result["complete_generator_families"] = sum(all(row["models"][slot].get("generation_status") == "returned" for row in result["rows"])
                                               for slot in ("deepseek", "claude"))
    result["diagnostics_outside_benchmark"] = {"model_list_requests": 1, "raw_API_connectivity": 1,
                                               "CLI_connectivity": 1, "CLI_connectivity_list_usd": .000148}
    write(ROOT / "validation/essay-paired-004/combined-report.json", result)
    payload = {"catalog": catalog, "catalog_sha256": digest(catalog), "report": result}
    template = (ROOT / "scripts/expansion-review.template.html").read_text(encoding="utf-8")
    html = template.replace("__REVIEW_DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    # The form contains metadata and original links, never reference text or review answers.
    for path in (ROOT / "private/essay-paired-004/index.html", ROOT / "validation/essay-paired-004/index.html"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    write(ROOT / "private/essay-paired-004/future-reviewer-assignment.json",
          {"status": "design_only_not_blind_pack", "packs": e.balanced_assignment([r["id"] for r in catalog["records"]])})
    return {"complete_generations": result["complete_generations"], "complete_generator_families": result["complete_generator_families"],
            "calls_recorded": result["calls_recorded"], "cli_list_price_estimate_usd": result["cli_list_price_estimate_usd"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "generate", "quality", "report"))
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    if args.action in ("freeze", "generate") and (not args.executable or not args.executable.is_file()):
        raise SystemExit("Pass the actual installed official Claude executable")
    if args.action == "generate" and not args.credential_file:
        raise SystemExit("Supply the authorized credential file")
    action = {"freeze": lambda: freeze(args.executable), "generate": lambda: generate(args.executable, args.credential_file),
              "quality": quality, "report": report}[args.action]
    print(json.dumps(action(), ensure_ascii=False, indent=2))
