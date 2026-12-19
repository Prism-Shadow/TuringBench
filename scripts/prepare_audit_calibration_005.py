"""Read-only reuse of the five approved source tasks; create a separate calibration pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import audit_calibration as c
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid, digest, read, sha256, write


def build(root):
    parent = root / "outputs/essay-paired-004"
    plan = frozen(parent / "plan.json")
    catalog = frozen(parent / "catalog.json", plan["catalog_sha256"])
    references = frozen(parent / "references.json", plan["references_sha256"])
    reports = {v: read(root / f"validation/essay-paired-004/human-review-{v:03d}.json") for v in (1, 2, 3)}
    # Trace actual human originals; no new votes are inferred from these approvals.
    evidence = {}
    for version, report in reports.items():
        name = "human-reviews" if version == 1 else "revision-reviews"
        original = parent / name / report["private_original_sha256"] / "original.json"
        if sha256(original) != report["private_original_sha256"]:
            raise Invalid("Source condition approval original changed")
        evidence[f"approval-{version}"] = {"report_sha256": digest(report), "original_sha256": sha256(original)}
    if reports[1]["catalog_sha256"] != digest(catalog):
        raise Invalid("Source review belongs to another catalog")
    initial = {r["source_id"]: r for r in reports[1]["rows"]}
    cases, lineage = [], {}
    for record in catalog["records"]:
        ident = record["id"]
        if initial[ident]["curator_action"] == "keep_current_conditions":
            conditions = record["conditions"]
            paths = {"deepseek": parent / "generation/results" / (ident + "--deepseek.json"),
                     "claude": root / "outputs/essay-paired-004-claude-cli-001/results" / (ident + ".json")}
            version = "original-confirmed"
        else:
            revision = 2 if ident == "essay-004-nanxiong-day" else 3
            run = root / f"outputs/essay-paired-004-conditions-{revision:03d}-run-001"
            run_plan = frozen(run / "plan.json")
            records = frozen(run / "records.json", run_plan["records_sha256"])
            selected = next(r for r in records if r["source_id"] == ident)
            approved = next(r for r in reports[revision]["rows"] if r["source_id"] == ident)
            if (not approved["conditions_and_scope_approved"] or
                    approved["conditions_sha256"] != selected["conditions_sha256"] or
                    selected["reference_sha256"] != record["reference_sha256"] or
                    run_plan["approval_report_sha256"] != digest(reports[revision])):
                raise Invalid("Selected generation is not bound to the approved conditions")
            conditions = selected["conditions"]
            paths = {family: run / "results" / (ident + "--" + family + ".json") for family in ("deepseek", "claude")}
            version = f"conditions-{revision:03d}"
        if hashlib.sha256(references[ident].encode()).hexdigest() != record["reference_sha256"]:
            raise Invalid("Reference text changed")
        texts = {"reference": references[ident]}
        for family, path in paths.items():
            result = frozen(path)
            if result["status"] != "returned" or result["conditions_sha256"] != digest(conditions):
                raise Invalid("Draft is failed or uses different conditions")
            if "text_sha256" in result and result["text_sha256"] != digest(result["text"]):
                raise Invalid("Draft text changed")
            texts[family] = result["text"]
        for kind, text in texts.items():
            case_id = "pilot-" + digest({"source": ident, "kind": kind, "version": version})[:16]
            cases.append({"id": case_id, "source_group": "author-" + digest(record["author"])[:16],
                          "split": "train", "task": {"mode": "quality", "genre": "散文", "conditions": conditions, "text": text},
                          "expectation": None})
            lineage[case_id] = {"source_id": ident, "version": version, "origin": kind,
                "conditions_sha256": digest(conditions), "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "generation_file": paths[kind].relative_to(root).as_posix() if kind in paths else None,
                "generation_file_sha256": sha256(paths[kind]) if kind in paths else None}
    return {"schema": "essay-audit-dataset/1", "purpose": "calibration_pilot", "cases": cases}, {
        "collection": "essay-paired-004", "reuse": "development_only; no new independent sources or human labels",
        "condition_approvals": evidence, "lineage": lineage,
        "source_review": "validation/essay-paired-004/README.md",
        "note": "Five existing authors, three texts each; current confirmed conditions are reused byte-for-byte."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        dataset, provenance = build(ROOT)
        result = c.prepare(dataset, args.output, provenance)
        write(args.output / "model-dataset.json", dataset)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (Invalid, FileExistsError, StopIteration) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
