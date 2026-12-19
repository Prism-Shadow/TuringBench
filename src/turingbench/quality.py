"""Objective gates. Passing these does not imply artistic quality or human authorship."""
from __future__ import annotations

from pathlib import Path
from .io import Invalid, local_file, read


def check(task: dict, artifact: dict, root: Path, *, capture_key: bytes | None = None) -> dict:
    req = task["requirements"]
    assets = artifact["assets"]
    checks = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add("task_id", task["id"] == artifact.get("task_id", task["id"]))
    add("output_kind", task["output_kind"] == artifact["kind"])
    counts = {m: sum(a["media_type"] == m for a in assets) for m in ("text", "image", "video", "events")}
    for media, minimum in req.get("min_assets", {}).items():
        add(f"assets_{media}", counts.get(media, 0) >= minimum)
    text = "\n".join(local_file(root, a["path"]).read_text(encoding="utf-8")
                     for a in assets if a["media_type"] == "text")
    if "min_chars" in req:
        add("min_chars", len(text) >= req["min_chars"], f"{len(text)} Unicode code points")
    if "max_chars" in req:
        add("max_chars", len(text) <= req["max_chars"], f"{len(text)} Unicode code points")
    for index, alternatives in enumerate(req.get("required_terms", [])):
        add(f"required_fact_{index}", any(term.casefold() in text.casefold() for term in alternatives))
    if "slide_count" in req:
        add("slide_count", counts["image"] == req["slide_count"])
    for a in assets:
        if a["media_type"] == "video" and "duration_ms" in req:
            low, high = req["duration_ms"]
            add("duration", low <= a.get("duration_ms", -1) <= high)
    if task["output_kind"] == "chat":
        event_assets = [a for a in assets if a["media_type"] == "events"]
        add("chat_log_present", len(event_assets) == 1)
        if len(event_assets) == 1:
            content = read(local_file(root, event_assets[0]["path"]))
            actions = content.get("actions", [])
            valid = (isinstance(actions, list) and bool(actions) and all(
                isinstance(a, dict) and a.get("type") in {"send", "wait"}
                and isinstance(a.get("text"), str) and isinstance(a.get("at_turn"), str)
                for a in actions))
            add("chat_action_schema", valid)
            if valid:
                sends = [a for a in actions if a["type"] == "send"]
                add("message_budget", len(sends) <= req.get("max_messages", 3))
                add("reply_length", all(len(a["text"]) <= req.get("max_reply_chars", 240) for a in sends))
                for turn in req.get("must_respond_to", []):
                    add(f"respond_{turn}", any(a["at_turn"] == turn and a["text"].strip() for a in sends))
                for turn in req.get("must_wait_at", []):
                    add(f"wait_{turn}", any(a["at_turn"] == turn and a["type"] == "wait" for a in actions)
                        and not any(a["at_turn"] == turn for a in sends))
    if task["output_kind"] == "trajectory":
        # A claimed 'success: true' is not sufficient evidence of goal completion.
        from .capture import verify
        capture = verify(task, artifact, root, capture_key)
        add("trusted_capture", True)
        add("goal_verified", capture.get("goal_verified") is True)
        add("real_environment", capture.get("environment_kind") in {"browser", "desktop", "game"})
        add("timing_separated", capture.get("timing_excludes_provider_latency") is True)
    return {"passed": all(c["passed"] for c in checks), "checks": checks,
            "note": "Objective gates only; independent quality assessment is still required."}
