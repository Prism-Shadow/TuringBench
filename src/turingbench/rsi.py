"""Immutable Skill candidates and held-out selection, independent of the optimizer algorithm."""
from __future__ import annotations

from pathlib import Path
from statistics import mean
from .io import Invalid, digest, sha256, write


def freeze(skill: Path, output: Path, training_tasks: list[dict], *, parent_sha256: str | None = None) -> dict:
    if not training_tasks or any(t["split"] != "train" for t in training_tasks):
        raise Invalid("Skill provenance must contain only training tasks")
    if output.exists():
        raise Invalid("Frozen State already exists")
    content = skill.read_text(encoding="utf-8")
    if not content.strip():
        raise Invalid("Cannot freeze an empty Skill")
    output.mkdir(parents=True)
    target = output / "SKILL.md"
    target.write_text(content, encoding="utf-8")
    state = {"schema_version": "1.0", "skill_sha256": sha256(target), "parent_sha256": parent_sha256,
             "training_tasks": {t["id"]: digest(t) for t in training_tasks},
             "permitted_test_payload": ["SKILL.md"], "training_answers_exported": False}
    write(output / "state.json", state)
    return state


def select(reference: list[dict], candidate: list[dict], expected_ids: list[str], *, quality_margin: float = 0) -> dict:
    """A deterministic candidate rule; test outcomes never select a Skill."""
    if quality_margin < 0 or quality_margin > .05:
        raise Invalid("Quality tolerance must be prespecified within [0, .05]")
    for rows in (reference, candidate):
        if len(rows) != len(expected_ids) or {r["task_id"] for r in rows} != set(expected_ids):
            raise Invalid("Selection requires full, unique validation-task coverage")
        if any(r["split"] != "val" or r["status"] != "scored" for r in rows):
            raise Invalid("Only valid held-out validation results may select a candidate")
    if len({r["panel"] for r in reference + candidate}) != 1:
        raise Invalid("Cannot compare human and proxy panels")
    refq, candq = mean(r["quality"] for r in reference), mean(r["quality"] for r in candidate)
    refr, candr = mean(r["reward"] for r in reference), mean(r["reward"] for r in candidate)
    accepted = candr > refr and candq >= refq - quality_margin
    return {"accepted": accepted, "reference_reward": refr, "candidate_reward": candr,
            "reference_quality": refq, "candidate_quality": candq, "quality_margin": quality_margin,
            "selection_evidence_sha256": digest({"reference": reference, "candidate": candidate}),
            "note": "Selection rule, not a statistical claim of significant improvement or noninferiority."}
