"""Ground every diagnostic in an immutable artifact, not a free-form accusation."""
from __future__ import annotations

from pathlib import Path
from .io import Invalid, fields, local_file, read, unit
from .direct_expression import CATEGORIES

TAGS = {"formulaic_transition", "redundant_summary", "unsupported_claim", "voice_mismatch",
        "repetitive_structure", "visual_hierarchy", "clutter", "typography", "contrast",
        "narrative_pacing", "continuity", "unnecessary_reply", "missed_context",
        "turn_timing", "repeated_action", "unproductive_exploration", "recovery", "other"} | set(CATEGORIES)


def validate(item: dict, pair: dict, root: Path) -> None:
    fields(item, {"slot", "asset_id", "tag", "locator", "evidence", "reason",
                  "suggestion", "confidence"})
    if item["slot"] not in {"A", "B"} or item["tag"] not in TAGS:
        raise Invalid("Unknown diagnostic slot or tag")
    unit(item["confidence"], "diagnostic confidence")
    for name in ("evidence", "reason", "suggestion"):
        if not isinstance(item[name], str) or not item[name].strip():
            raise Invalid(f"Diagnostic requires {name}")
    assets = {a["id"]: a for a in pair["slots"][item["slot"]]["assets"]}
    if item["asset_id"] not in assets:
        raise Invalid("Diagnostic points to an unknown asset")
    asset = assets[item["asset_id"]]
    loc = item["locator"]
    if not isinstance(loc, dict) or "kind" not in loc:
        raise Invalid("Diagnostic requires a typed locator")
    path = local_file(root, asset["path"])
    if loc["kind"] == "text_span":
        fields(loc, {"kind", "start", "end"})
        if asset["media_type"] != "text":
            raise Invalid("Text locator on non-text asset")
        text = path.read_text(encoding="utf-8")
        start, end = loc["start"], loc["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise Invalid("Invalid Unicode code-point span")
        if text[start:end] != item["evidence"]:
            raise Invalid("Diagnostic quote does not match its exact text span")
    elif loc["kind"] == "bbox":
        fields(loc, {"kind", "x", "y", "width", "height"})
        if asset["media_type"] != "image" or "width" not in asset or "height" not in asset:
            raise Invalid("Bounding box requires image dimensions")
        if any(type(loc[k]) is not int for k in ("x", "y", "width", "height")):
            raise Invalid("Bounding box uses integer pixels")
        if (loc["x"] < 0 or loc["y"] < 0 or loc["width"] <= 0 or loc["height"] <= 0
                or loc["x"] + loc["width"] > asset["width"]
                or loc["y"] + loc["height"] > asset["height"]):
            raise Invalid("Bounding box is outside the image")
    elif loc["kind"] == "time_range":
        fields(loc, {"kind", "start_ms", "end_ms"})
        if asset["media_type"] != "video" or "duration_ms" not in asset:
            raise Invalid("Time locator requires video duration")
        if (type(loc["start_ms"]) is not int or type(loc["end_ms"]) is not int
                or not 0 <= loc["start_ms"] < loc["end_ms"] <= asset["duration_ms"]):
            raise Invalid("Time range is outside the clip")
    elif loc["kind"] == "event_range":
        fields(loc, {"kind", "event_ids"})
        if asset["media_type"] != "events":
            raise Invalid("Event locator on non-event asset")
        content = read(path)
        rows = content.get("events", []) + content.get("turns", []) + content.get("actions", [])
        by_id = {row["id"]: row for row in rows}
        if (not isinstance(loc["event_ids"], list) or not loc["event_ids"]
                or any(e not in by_id for e in loc["event_ids"])):
            raise Invalid("Unknown event in diagnostic")
        # Text diagnoses must quote an actual turn/action when one is available.
        texts = [by_id[e].get("text", "") for e in loc["event_ids"]]
        if any(texts) and not any(item["evidence"] in text for text in texts):
            raise Invalid("Diagnostic evidence does not occur in the selected events")
    else:
        raise Invalid("Unknown locator kind")
