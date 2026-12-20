"""Evaluator-side capture receipts; a solver's self-reported success is never trusted."""
from __future__ import annotations

import hmac
import hashlib
from pathlib import Path
from .io import Invalid, digest, local_file, read, write


def sign(payload: dict, key: bytes) -> str:
    if len(key) < 32:
        raise Invalid("Capture signing key must contain at least 32 bytes")
    return hmac.new(key, digest(payload).encode(), hashlib.sha256).hexdigest()


def seal(task: dict, assets: list[dict], *, session_id: str, environment: str,
         goal_verified: bool, latency_separated: bool, key: bytes) -> dict:
    if environment not in {"browser", "desktop", "game"}:
        raise Invalid("Capture must name the real environment type")
    payload = {"task_sha256": digest(task), "assets_sha256": digest(assets), "session_id": session_id,
               "environment_kind": environment, "goal_verified": goal_verified,
               "timing_excludes_provider_latency": latency_separated}
    return {"payload": payload, "hmac_sha256": sign(payload, key)}


def verify(task: dict, artifact: dict, root: Path, key: bytes | None) -> dict:
    if key is None:
        raise Invalid("Behavior grading requires the evaluator's capture key; no score is available")
    capture = artifact.get("capture", {})
    if set(capture) != {"receipt"}:
        raise Invalid("Missing signed evaluator capture receipt")
    receipt = read(local_file(root, capture["receipt"]))
    if set(receipt) != {"payload", "hmac_sha256"}:
        raise Invalid("Malformed capture receipt")
    payload = receipt["payload"]
    if not isinstance(receipt["hmac_sha256"], str) or not hmac.compare_digest(sign(payload, key), receipt["hmac_sha256"]):
        raise Invalid("Capture signature invalid")
    if payload.get("task_sha256") != digest(task) or payload.get("assets_sha256") != digest(artifact["assets"]):
        raise Invalid("Capture does not bind the current task/assets")
    if payload.get("environment_kind") != task["scenario"]:
        raise Invalid("Capture environment does not match the task")
    return payload
