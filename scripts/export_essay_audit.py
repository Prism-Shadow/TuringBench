"""Export replayed metrics and a public audit manifest without original article bodies."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.essay_discriminator import frozen, report
from turingbench.io import Invalid, digest, read, sha256, write
from verify_essay_run import verify


def export(folder: Path, target: Path) -> dict:
    audit = verify(folder)
    plan = frozen(folder / "plan.json")
    result = report(folder)
    generations = read(folder / "generation.json")
    key = {x["blind_id"]:x for x in frozen(folder / "key.json")["roster"]}
    names = ["manifest.json", "report.json", "audit.json", "D_train.json", "D_test.json"]
    if any((target / name).exists() for name in names):
        raise Invalid("Audit export exists; select a new revision directory")
    manifest = {
        "schema": "essay-public-audit/1", "run": folder.name,
        "plan_sha256": digest(plan), "dataset_sha256": plan["dataset_sha256"],
        "runner_at_freeze_sha256": plan["code_sha256"], "provider": plan["provider"],
        "generator": plan["generator"], "length_repairs": plan.get("length_repairs", 0),
        "skip_unmatched_pairs": plan.get("skip_unmatched_pairs", False),
        "model_families": 1, "independent_human_reviewers": 0,
        "formal_calibrated": False,
        "private_artifact_sha256": {name:sha256(folder/name) for name in
                                    ["plan.json", "key.json", "generation.json", "predictions.json", "started.json"]},
        "sources": [{k:s[k] for k in ("source_id", "source_group", "split", "era_cohort",
                                       "record_sha256", "reference_sha256")} |
                    {"length":s["brief"]["length"]} for s in plan["samples"]],
        "generations": [{k:g.get(k) for k in ("source_id", "status", "complete", "length_ok", "character_count", "text_sha256")} |
                        {"attempts":[{k:a.get(k) for k in ("revision", "status", "character_count", "text_sha256", "receipt", "error")}
                                     for a in g.get("attempts", [g])]} for g in generations],
        "judgments": [],
        "public_scope": "No original source bodies, quoted diagnoses, private human reviews or credentials. Local originals are required to replay text-level verification.",
    }
    for a in read(folder / "predictions.json"):
        r = key[a["blind_id"]]
        item = {k:r[k] for k in ("source_id", "label", "split")}
        item.update({k:a.get(k) for k in ("role", "status", "config_sha256", "input_sha256", "receipt", "error")})
        if "raw" in a:
            item["raw_response_sha256"] = digest(a["raw"])
        if a.get("prediction"):
            p = a["prediction"]
            item["prediction"] = {k:p[k] for k in ("p_ai", "quality", "recognized", "decision")}
            item["evidence_spans"] = [{"start":e["start"], "end":e["end"],
                                       "quote_sha256":digest(e["quote"]), "reason_sha256":digest(e["reason"])} for e in p["evidence"]]
        manifest["judgments"].append(item)
    target.mkdir(parents=True, exist_ok=True)
    write(target / "manifest.json", manifest)
    write(target / "report.json", result)
    write(target / "audit.json", audit)
    for role in ("D_train", "D_test"):
        write(target / (role + ".json"), read(folder / (role + ".json")))
    return {"target":str(target), "actual_calls":audit["actual_calls"], "calibrated":result["calibrated"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.folder, args.target), ensure_ascii=False))
    except Invalid as exc:
        parser.exit(1, str(exc) + "\n")
