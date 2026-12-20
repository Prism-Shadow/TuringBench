"""Audit actual artifacts. Absence of human data never becomes a synthetic success."""
from __future__ import annotations

from pathlib import Path
from .io import Invalid, digest, read
from .protocol import artifact, human_reference, suite


def audit(root: Path) -> dict:
    tasks = suite(root / "tasks")
    references = {}
    failures = []
    for manifest in sorted((root / "references").glob("*/artifact.json")):
        try:
            art = artifact(manifest)
            t = next((t for t in tasks if t["id"] == art["task_id"]), None)
            if t is None:
                raise Invalid("Reference points to an unknown task")
            human_reference(art, t["id"], digest(t))
            references.setdefault(t["id"], []).append(str(manifest.relative_to(root)))
        except Invalid as exc:
            failures.append({"path": str(manifest.relative_to(root)), "error": str(exc)})
    missing = [t["id"] for t in tasks if t["id"] not in references]
    # These are external verification records, never default true.
    evidence_path = root / "validation" / "release-evidence.json"
    evidence = read(evidence_path) if evidence_path.exists() else {}
    gates = {"task_matrix": len(tasks) == 36 and len({t["domain"] for t in tasks}) == 4,
             "human_references_complete": not missing and not failures,
             "human_panel_calibrated": False, "harbor_end_to_end": False,
             "multimodel_baselines": False, "heldout_rsi_experiment": False,
             "published_data_revision": False, "behavior_environments_verified": False}
    # Record existence is necessary but never sufficient. Until evidence verifiers
    # for these gates are implemented, claims remain pending (fail closed).
    return {"release_ready": all(gates.values()), "gates": gates,
            "task_count": len(tasks), "verified_reference_count": len(references),
            "missing_reference_tasks": missing, "invalid_references": failures,
            "external_evidence_submitted": sorted(evidence.keys()),
            "note": "Remaining gates require independent checks; a hand-edited flag cannot certify release."}
