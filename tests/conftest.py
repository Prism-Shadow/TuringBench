from pathlib import Path
import pytest
from turingbench.io import digest, write
from turingbench.protocol import asset_record


@pytest.fixture
def brief():
    return {"id": "writing-test-001", "domain": "writing", "scenario": "story", "split": "test",
            "source_group": "original-brief-001", "language": "en", "output_kind": "text",
            "prompt": "Write a complete scene about a volunteer repairing a broken radio. Preserve the facts in the brief and submit only the story.",
            "requirements": {"min_assets": {"text": 1}, "min_chars": 20},
            "quality_threshold": .7,
            "provenance": {"brief_authorship": "ai_assisted", "license": "Apache-2.0", "sources": []}}


def make_artifact(root: Path, task: dict, producer: str = "fixture", *, content: str = "The radio clicked. Mara held the wire steady.") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    text = root / "submission.txt"
    text.write_text(content, encoding="utf-8")
    data = {"schema_version": "1.0", "task_id": task["id"], "kind": "text",
            "producer": {"type": producer, "id": "test-" + producer},
            "assets": [asset_record(text, "body", "text")]}
    if producer == "human":
        data["reference"] = {"source_url": "consent://fixture-not-real", "license": "test-only",
            "author_id": "test-author", "consent_record": "fixture", "authorship_attestation": "human_without_generative_ai",
            "task_sha256": digest(task), "conditions": "fixture", "reviewer_id": "test-reviewer",
            "verified": True, "quality_approved": True}
    write(root / "artifact.json", data)
    return root / "artifact.json"
