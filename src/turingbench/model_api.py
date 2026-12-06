"""Bounded provider calls. Credentials are read only from explicitly named environment variables."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .io import Invalid, digest


@dataclass(frozen=True)
class Provider:
    protocol: str
    base_url: str
    key_env: str
    model: str

    @classmethod
    def from_env(cls) -> "Provider":
        if os.environ.get("ANTHROPIC_AUTH_TOKEN") and os.environ.get("ANTHROPIC_BASE_URL"):
            return cls("anthropic", os.environ["ANTHROPIC_BASE_URL"], "ANTHROPIC_AUTH_TOKEN",
                       os.environ.get("ANTHROPIC_MODEL", ""))
        if os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL"):
            return cls("openai", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                       "OPENAI_API_KEY", os.environ["OPENAI_MODEL"])
        raise Invalid("No explicit model/provider environment configuration; no credentials were searched on disk")


def complete(provider: Provider, prompt: str, *, system: str, max_tokens: int = 2048,
             temperature: float = .4, thinking: str | None = None) -> tuple[str, dict]:
    parsed = urlsplit(provider.base_url)
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query:
        raise Invalid("Provider URL must be HTTPS without embedded credentials/query")
    if not provider.model or not 1 <= max_tokens <= 8192:
        raise Invalid("An explicit model and bounded output budget are required")
    if thinking not in (None, "disabled"):
        raise Invalid("Only explicit disabled thinking is supported; otherwise retain provider default")
    if thinking is not None and (provider.protocol != "anthropic" or parsed.hostname != "api.deepseek.com"):
        raise Invalid("Explicit thinking setting is currently verified only for DeepSeek Messages API")
    key = os.environ.get(provider.key_env)
    if not key:
        raise Invalid("Configured credential environment variable is absent")
    messages = [{"role": "user", "content": prompt}]
    headers = {"Content-Type": "application/json"}
    base = provider.base_url.rstrip("/")
    if provider.protocol == "anthropic":
        url = base + ("/messages" if base.endswith("/v1") else "/v1/messages")
        headers.update({"x-api-key": key, "Authorization": "Bearer " + key, "anthropic-version": "2023-06-01"})
        body = {"model": provider.model, "max_tokens": max_tokens, "temperature": temperature,
                "system": system, "messages": messages}
    elif provider.protocol == "openai":
        url = base + "/chat/completions"
        headers["Authorization"] = "Bearer " + key
        body = {"model": provider.model, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [{"role": "system", "content": system}] + messages}
    else:
        raise Invalid("Unsupported provider protocol")
    if thinking is not None:
        body["thinking"] = {"type": thinking}
    started = time.monotonic()
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        # Never echo provider error bodies or headers: upstream proxies may reflect secrets.
        raise Invalid(f"Provider request failed with HTTP {exc.code}; no score recorded") from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        raise Invalid("Provider transport/response failure; no score recorded") from None
    try:
        if provider.protocol == "anthropic":
            text = "\n".join(block["text"] for block in result["content"] if block.get("type") == "text")
            stop = result.get("stop_reason")
        else:
            text = result["choices"][0]["message"]["content"]
            stop = result["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError):
        raise Invalid("Unexpected provider response shape") from None
    if not isinstance(text, str) or not text.strip():
        raise Invalid("Provider returned no textual output")
    # Do not write accidentally echoed credentials into an artifact or trace.
    if key in text:
        raise Invalid("Provider echoed a credential; response discarded")
    receipt = {"protocol": provider.protocol, "provider_host": parsed.hostname,
               "requested_model": provider.model, "response_model": result.get("model"),
               "request_id": result.get("id"), "usage": result.get("usage", {}),
               "duration_ms": round((time.monotonic() - started) * 1000),
               "stop_reason": stop, "prompt_sha256": digest({"system": system, "prompt": prompt}),
               "max_tokens": max_tokens, "temperature": temperature, "cost_usd": None,
               "thinking": thinking or "provider_default",
               "version_note": "Response model is provider-reported; alias immutability is not established."}
    return text, receipt
