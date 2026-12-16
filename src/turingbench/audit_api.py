"""Explicit, bounded judge profiles; never silently substitute providers or retry."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .io import Invalid, digest, fields
from .model_api import Provider, complete as legacy_complete


def validate_profile(profile):
    fields(profile, {"id", "family", "protocol", "base_url", "model", "key_env", "strict_json", "effort"},
           {"wire_protocol"})
    for key in ("id", "family", "model", "key_env"):
        if not isinstance(profile[key], str) or not profile[key].strip():
            raise Invalid("Explicit provider metadata required")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", profile["key_env"]):
        raise Invalid("Credential must be an environment variable name")
    if not isinstance(profile["base_url"], str):
        raise Invalid("Invalid provider URL")
    parsed = urlsplit(profile["base_url"])
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        raise Invalid("Provider URL must be HTTPS without credentials, query or fragment")
    if profile["protocol"] not in ("legacy", "responses", "messages") or type(profile["strict_json"]) is not bool:
        raise Invalid("Unsupported audit transport")
    if profile["effort"] not in (None, "low", "medium", "high", "max"):
        raise Invalid("Unsupported reasoning effort")
    if profile["protocol"] == "legacy":
        if profile.get("wire_protocol") not in ("openai", "anthropic") or profile["strict_json"] or profile["effort"]:
            raise Invalid("Legacy transport has no native schema/effort support")
    elif "wire_protocol" in profile:
        raise Invalid("wire_protocol is only for legacy transport")
    return profile


def current_profile():
    p = Provider.from_env()
    return validate_profile({"id": "current", "family": "unverified-current", "protocol": "legacy",
        "wire_protocol": p.protocol, "base_url": p.base_url, "model": p.model, "key_env": p.key_env,
        "strict_json": False, "effort": None})


def body_for(profile, request, max_tokens):
    validate_profile(profile)
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise Invalid("Output token budget must be 1..8192")
    schema = request["schema"] if profile["strict_json"] else None
    base = profile["base_url"].rstrip("/")
    if profile["protocol"] == "responses":
        body = {"model": profile["model"], "instructions": request["system"],
                "input": [{"role": "user", "content": request["prompt"]}],
                "max_output_tokens": max_tokens, "store": False}
        if profile["effort"]:
            body["reasoning"] = {"effort": profile["effort"]}
        if schema:
            body["text"] = {"format": {"type": "json_schema", "name": "turingbench_audit",
                                      "strict": True, "schema": schema}}
        return base + "/responses", body
    if profile["protocol"] == "messages":
        body = {"model": profile["model"], "system": request["system"], "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": request["prompt"]}]}
        output = {}
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        if profile["effort"]:
            output["effort"] = profile["effort"]
            body["thinking"] = {"type": "adaptive"}
        if output:
            body["output_config"] = output
        return base + ("/messages" if base.endswith("/v1") else "/v1/messages"), body
    raise Invalid("Legacy transport uses the existing bounded provider client")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Invalid("Provider redirect refused; configure the intended endpoint explicitly")


def complete(profile, request, max_tokens):
    validate_profile(profile)
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise Invalid("Output token budget must be 1..8192")
    key = os.environ.get(profile["key_env"])
    if not key:
        raise Invalid("Configured credential variable is absent")
    if profile["protocol"] == "legacy":
        provider = Provider(profile["wire_protocol"], profile["base_url"], profile["key_env"], profile["model"])
        thinking = "disabled" if (provider.protocol == "anthropic" and
            urlsplit(provider.base_url).hostname == "api.deepseek.com") else None
        return legacy_complete(provider, request["prompt"], system=request["system"], max_tokens=max_tokens,
                               temperature=0, thinking=thinking)
    url, body = body_for(profile, request, max_tokens)
    headers = {"Content-Type": "application/json"}
    if profile["protocol"] == "responses":
        headers["Authorization"] = "Bearer " + key
    else:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    started = time.monotonic()
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise Invalid(f"Provider HTTP {exc.code}; response body withheld") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise Invalid("Provider transport or JSON failure") from None
    # Providers/proxies may reflect credentials in arbitrary response fields.
    if key in json.dumps(result, ensure_ascii=False):
        raise Invalid("Credential reflected by provider; response discarded")
    try:
        if profile["protocol"] == "responses":
            blocks = [c for item in result["output"] if item.get("type") == "message" for c in item["content"]]
            text = "\n".join(c["text"] for c in blocks if c.get("type") == "output_text")
            stop = "refusal" if any(c.get("type") == "refusal" for c in blocks) else result.get("status")
        else:
            text = "\n".join(c["text"] for c in result["content"] if c.get("type") == "text")
            stop = result.get("stop_reason")
        if not isinstance(text, str):
            raise TypeError()
    except (KeyError, TypeError, AttributeError):
        raise Invalid("Unexpected provider response shape") from None
    receipt = {"protocol": profile["protocol"], "provider_host": urlsplit(url).hostname,
        "requested_model": profile["model"], "response_model": result.get("model"),
        "request_id": result.get("id"), "stop_reason": stop, "usage": result.get("usage", {}),
        "duration_ms": round((time.monotonic() - started) * 1000), "max_tokens": max_tokens,
        "effort": profile["effort"], "strict_json": bool(profile["strict_json"] and request["schema"]),
        "prompt_sha256": digest({"system": request["system"], "prompt": request["prompt"]}),
        "body_sha256": digest(body), "cost_usd": None}
    return text, receipt
