"""Build a private, prefilled page for the original reviewer. Never cast a vote."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import audit_calibration as c
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid, digest, fields, loads


def followup(folder, source, *, root=ROOT):
    folder = c.private_path(folder, root)
    raw = Path(source).read_bytes()
    original = loads(raw.decode("utf-8-sig"))
    fields(original, {"schema", "packet_sha256", "slot", "reviewer_id", "status", "independent",
                      "unassisted", "seen_model_verdicts", "answers"})
    slot = c.safe_id(original["slot"])
    if (original["schema"] != "essay-audit-human-review/1" or slot not in ("reviewer-a", "reviewer-b")
            or original["status"] not in ("draft", "final")):
        raise Invalid("Expected the reviewer's original calibration file")
    c.reviewer_key(original["reviewer_id"])
    if any(type(original[k]) is not bool for k in ("independent", "seen_model_verdicts", "unassisted")):
        raise Invalid("Use the original page to finish missing declarations")
    package = c.opened(folder)
    packet = frozen(folder / f"{slot}.packet.json", original["packet_sha256"])
    if packet["package_sha256"] != digest(package) or packet["slot"] != slot:
        raise Invalid("Wrong package or reviewer slot")
    mapping = frozen(folder / f"{slot}.mapping.json")
    cases = {x["id"]: x for x in package["dataset"]["cases"]}
    if (not isinstance(original["answers"], dict) or set(original["answers"]) != set(mapping)
            or set(mapping.values()) != set(cases) or len(mapping) != len(cases)
            or {item["id"] for item in packet["items"]} != set(mapping)):
        raise Invalid("This shortcut requires an answer for each item. Use the original form for partial reviews.")
    repairs = []
    for n, item in enumerate(packet["items"], 1):
        case = cases[mapping[item["id"]]]
        if c.packet_item(case, slot, package) != item:
            raise Invalid("Review item does not match this version of the manuscript")
        try:
            c.validate_answer(original["answers"][item["id"]], case["task"])
        except Invalid as exc:
            repairs.append({"number": n, "item": item, "error": str(exc)})
    sha = hashlib.sha256(raw).hexdigest()
    if original["status"] == "draft":
        backup = folder / "pending" / sha / "original.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            with backup.open("xb") as out:
                out.write(raw)
        if backup.read_bytes() != raw:
            raise Invalid("Archived draft has changed")
    elif (folder / "intake" / sha / "original.json").read_bytes() != raw:
        raise Invalid("Final submission differs from its registered original")
    return {"original": original, "original_sha256": sha, "repairs": repairs}


def build(folder, source, *, root=ROOT):
    data = followup(folder, source, root=root)
    slot, sha = data["original"]["slot"], data["original_sha256"]
    path = c.private_path(Path(folder) / f"{slot}-followup-{sha[:10]}.html", root)
    template = (ROOT / "scripts/audit-followup.template.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    if path.exists():
        if path.read_text(encoding="utf-8") != page:
            raise Invalid("A different follow-up page already exists")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(page)
    return {"path": str(path), "slot": slot, "submitted_status": data["original"]["status"],
            "answered": len(data["original"]["answers"]), "items_to_check": [r["number"] for r in data["repairs"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.folder, args.source), ensure_ascii=False))
    except (Invalid, OSError) as exc:
        parser.exit(2, f"{exc}\n")
