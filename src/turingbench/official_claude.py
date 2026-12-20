"""Explicit pure-text official CLI transport; credentials never enter stored artifacts."""
import json
import os
import re
import subprocess
import time

from .essay_discriminator import immutable
from .io import Invalid


def environment(credential, host):
    content = credential.read_text(encoding="utf-8-sig")
    matches = re.findall(r"(?im)^claude\s*[:：]\s*(sk-[A-Za-z0-9_-]+)\s*$", content)
    if len(matches) != 1:
        raise Invalid("Expected one explicitly labeled Claude key")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE_"))}
    env.update(ANTHROPIC_API_KEY=matches[0], ANTHROPIC_BASE_URL=host,
               CLAUDE_CODE_MAX_RETRIES="0", CLAUDE_CODE_MAX_OUTPUT_TOKENS="8192",
               CLAUDE_CODE_DISABLE_THINKING="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    return env, matches[0]


def request(plan, system, prompt):
    return {"system": system, "prompt": prompt, "model": plan["model"], "host": plan["host"],
            "max_output_tokens": plan["max_output_tokens"], "temperature": plan["temperature"],
            "max_budget_usd": plan["max_budget_usd_per_invocation"]}


def call(run, executable, env, secret, plan, ident, system, prompt):
    folder = run / "calls"
    immutable(folder / (ident + ".request.json"), request(plan, system, prompt))
    scratch = run / "isolated" / ident
    scratch.mkdir(parents=True, exist_ok=False)
    args = [str(executable), "--bare", "--print", "--tools", "", "--disable-slash-commands",
            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
            "--output-format", "json", "--model", plan["model"],
            "--max-budget-usd", str(plan["max_budget_usd_per_invocation"]), "--system-prompt", system]
    start = time.monotonic()
    try:
        child = subprocess.run(args, input=prompt, text=True, encoding="utf-8", capture_output=True,
                               env=env, cwd=scratch, timeout=180,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if secret in child.stdout or secret in child.stderr:
            raise Invalid("Credential echoed; CLI output discarded")
        value = json.loads(child.stdout)
        ok = (child.returncode == 0 and isinstance(value, dict) and value.get("subtype") == "success"
              and not value.get("is_error") and value.get("num_turns") == 1
              and isinstance(value.get("result"), str) and bool(value["result"].strip()))
        row = {"status": "returned" if ok else "invalid", "text": value.get("result") if ok else None,
               "exit_code": child.returncode, "receipt": value,
               "duration_ms": round((time.monotonic()-start)*1000),
               "cost_basis": "CLI list-price estimate; gateway invoice may differ"}
    except (OSError, subprocess.TimeoutExpired, ValueError, Invalid) as exc:
        row = {"status": "invalid", "text": None, "error": type(exc).__name__,
               "duration_ms": round((time.monotonic()-start)*1000)}
    immutable(folder / (ident + ".response.json"), row)
    return row
