"""Validate tasks, normalized artifacts and auditable human references."""
from __future__ import annotations

import re
from pathlib import Path
from .io import Invalid, digest, fields, local_file, read, sha256, unit

DOMAINS = {"writing", "visual", "social", "behavior"}
KINDS = {"text", "web", "slides", "video", "chat", "trajectory"}
MEDIA = {"text", "image", "video", "events"}
EXTENSIONS = {"text": {".txt", ".md"}, "image": {".png", ".jpg", ".jpeg"},
              "video": {".mp4", ".webm"}, "events": {".json"}}


def task(data: dict) -> dict:
    fields(data, {"id", "domain", "scenario", "split", "source_group", "language",
                  "prompt", "output_kind", "requirements", "quality_threshold", "provenance"})
    for key in ("id", "scenario", "source_group"):
        if not isinstance(data[key], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]+", data[key]):
            raise Invalid(f"Invalid {key}")
    if data["domain"] not in DOMAINS or data["output_kind"] not in KINDS:
        raise Invalid("Unknown domain/output kind")
    if data["split"] not in {"train", "val", "test"}:
        raise Invalid("Unknown split")
    if data["language"] not in {"en", "zh"}:
        raise Invalid("Unsupported language")
    if not isinstance(data["prompt"], str) or len(data["prompt"]) < 80:
        raise Invalid("Task prompt is missing or too short")
    if not isinstance(data["requirements"], dict) or not data["requirements"]:
        raise Invalid("Task requires an explicit quality contract")
    unit(data["quality_threshold"], "quality_threshold")
    fields(data["provenance"], {"brief_authorship", "license", "sources"})
    if data["provenance"]["brief_authorship"] not in {"ai_assisted", "human"}:
        raise Invalid("Brief authorship must be disclosed")
    return data


def suite(directory: Path) -> list[dict]:
    items = [task(read(p)) for p in sorted(directory.glob("*.json"))]
    if not items:
        raise Invalid("No tasks")
    seen, groups = set(), {}
    for item in items:
        if item["id"] in seen:
            raise Invalid("Duplicate task ID")
        seen.add(item["id"])
        old = groups.setdefault(item["source_group"], item["split"])
        if old != item["split"]:
            raise Invalid(f"Source group crosses splits: {item['source_group']}")
    return items


def artifact(manifest: Path) -> dict:
    data = read(manifest)
    fields(data, {"schema_version", "task_id", "kind", "producer", "assets"},
           {"capture", "reference"})
    if data["schema_version"] != "1.0" or data["kind"] not in KINDS:
        raise Invalid("Unsupported artifact schema/kind")
    fields(data["producer"], {"type", "id"}, {"model", "state_sha256"})
    if data["producer"]["type"] not in {"model", "human", "fixture"}:
        raise Invalid("Unknown producer type")
    if not isinstance(data["producer"]["id"], str) or not data["producer"]["id"].strip():
        raise Invalid("Producer ID is required")
    if not isinstance(data["assets"], list) or not data["assets"]:
        raise Invalid("Artifact has no assets")
    asset_ids = set()
    for asset in data["assets"]:
        fields(asset, {"id", "path", "media_type", "sha256"},
               {"width", "height", "duration_ms"})
        if not re.fullmatch(r"[a-zA-Z0-9-]+", asset["id"]) or asset["id"] in asset_ids:
            raise Invalid("Invalid/duplicate asset ID")
        asset_ids.add(asset["id"])
        if asset["media_type"] not in MEDIA:
            raise Invalid("Unsupported media type")
        path = local_file(manifest.parent, asset["path"])
        if path.suffix.lower() not in EXTENSIONS[asset["media_type"]]:
            raise Invalid("Media extension does not match the declared media type")
        if sha256(path) != asset["sha256"]:
            raise Invalid("Asset checksum mismatch")
        for key in ("width", "height", "duration_ms"):
            if key in asset and (type(asset[key]) is not int or asset[key] <= 0):
                raise Invalid(f"Invalid {key}")
    return data


def human_reference(data: dict, task_id: str, task_hash: str) -> None:
    if data["producer"]["type"] != "human" or data["task_id"] != task_id:
        raise Invalid("Reference must be a human artifact for this exact task")
    ref = data.get("reference", {})
    fields(ref, {"source_url", "license", "author_id", "consent_record",
                 "authorship_attestation", "task_sha256", "conditions", "reviewer_id",
                 "verified", "quality_approved"})
    if ref["verified"] is not True or ref["quality_approved"] is not True:
        raise Invalid("Reference has not passed provenance and quality review")
    if ref["authorship_attestation"] != "human_without_generative_ai":
        raise Invalid("Reference authorship is not eligible for the human anchor pool")
    if ref["task_sha256"] != task_hash:
        raise Invalid("Reference was produced for a different task revision")
    for key in ("source_url", "license", "author_id", "consent_record", "conditions", "reviewer_id"):
        if not isinstance(ref[key], str) or not ref[key].strip():
            raise Invalid(f"Reference requires {key}")
    if ref["reviewer_id"] == ref["author_id"]:
        raise Invalid("Reference requires independent provenance/quality review")


def asset_record(path: Path, asset_id: str, media_type: str, **metadata) -> dict:
    return {"id": asset_id, "path": path.name, "media_type": media_type,
            "sha256": sha256(path), **metadata}
