"""Replay the two-stage human review receipt for essay-paired-003, entirely offline."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from essay_review_desk import BUNDLE, DESK, RUN, inline, score, validate
from run_essay_paired import ROOT, digest, frozen, read, sha256
from turingbench.io import Invalid, local_file, write


INTAKE = RUN / "review-intake-001"
PUBLIC = ROOT / "validation/essay-paired-003/human-review-001.json"


def require(condition, message):
    if not condition:
        raise Invalid(message)


def final_ballot(snapshots, pack):
    """Count a real complete return only when it preserves the other exports from that reader."""
    unique = {digest(review): review for review in snapshots}
    complete = []
    for review in unique.values():
        checked = validate(review, pack)
        if checked["locked"] and checked["material_decisions"] == len(pack["facts"]["questions"]):
            complete.append(review)
    require(len(complete) == 1, "Missing or conflicting complete returns from one reader")
    final = complete[0]
    for review in unique.values():
        require(all(review[k] == final[k] for k in ("alias", "exposure")), "Conflicting reader or exposure")
        if review["locked"]:
            require(all(review[k] == final[k] for k in ("sealed_at", "blind")), "Conflicting sealed judgments")
        for phase in ("blind", "facts"):
            for item, answers in review[phase].items():
                require(answers.items() <= final[phase].get(item, {}).items(), "A previous answer needs reconciliation")
    return final


def read_receipt(pack):
    manifest = frozen(INTAKE / "manifest.json")
    require(manifest["schema"] == "paired-essay-review-intake/1" and manifest["pack"] == pack["version"],
            "Intake and pack do not match")
    files = manifest["files"]
    names = {entry["file"] for entry in files}
    originals = INTAKE / "originals"
    require(len(names) == len(files) and names == {p.name for p in originals.glob("*.json")}, "Export inventory mismatch")
    groups = defaultdict(list)
    for entry in files:
        path = local_file(originals, entry["file"])
        require(sha256(path) == entry["file_sha256"], "Original export checksum mismatch")
        review = read(path)
        checked = validate(review, pack)
        rid = checked["review_digest"]
        require((rid, review["alias"], checked["material_decisions"], review["locked"]) ==
                (entry["review_digest"], entry["alias"], entry["material_decisions"], entry["locked"]),
                "Export metadata mismatch")
        archive = RUN / "human-reviews" / pack["version"] / digest(review["alias"]) / (rid + ".json")
        require(frozen(archive, rid) == review, "Registered snapshot differs from the submitted export")
        groups[review["alias"]].append(review)
    finals = [final_ballot(groups[alias], pack) for alias in sorted(groups)]
    require([{"alias": r["alias"], "review_digest": digest(r)} for r in finals] == manifest["selected"],
            "Different final judgments selected by the receipt")
    return len(files), finals


def verify_key(pack, key):
    plan = frozen(RUN / "plan.json")
    require(pack["blind"]["plan"] == digest(plan) and key["version"] == pack["version"], "Pack or key mismatch")
    dataset = frozen(RUN / "dataset.json", plan["dataset_digest"])
    items = {i["id"]: i for i in dataset["fresh"]}
    pairs = pack["blind"]["pairs"]
    require({p["id"] for p in pairs} == set(key["mapping"]), "Missing or unexpected blind pair")
    for p in pairs:
        m = key["mapping"][p["id"]]
        item = items[m["source_id"]]
        row = frozen(RUN / "fresh/results" / (item["id"] + ".json"))
        bodies = {"human": item["human"], "ai": row["text"]}
        require({m["A"], m["B"]} == set(bodies) and all(p[s] == bodies[m[s]] for s in ("A", "B"))
                and p["common"] == item["conditions"], "Key does not match the original matched texts")


def eligible(r, pair_id):
    return r["exposure"] == "unseen" and r["blind"][pair_id]["familiar"] == "none"


def summarize(pack, key, count, readers):
    require(len(readers) >= 2, "Agreement needs at least two complete returns")
    tallies = [score(r, pack, key) for r in readers]
    source = Counter()
    preference = Counter()
    for t in tallies:
        source.update({k: t["source_identification"][k] for k in ("eligible_pairs", "decided", "correct", "undecided")})
        preference.update(t["reading_preference"])
    pairs = {p["id"]: p for p in pack["blind"]["pairs"]}
    quality = {"human": Counter(), "ai": Counter()}
    fairness = Counter()
    common_pairs = gate = source_agreement = preference_agreement = 0
    for pid in pairs:
        rows = [r["blind"][pid] for r in readers if eligible(r, pid)]
        for row in rows:
            fairness[row["fairness"]] += 1
            for s in ("A", "B"):
                quality[key["mapping"][pid][s]][row["quality" + s]] += 1
        if len(rows) == len(readers):
            common_pairs += 1
            gate += all(row["fairness"] == "fair" and row["qualityA"] == row["qualityB"] == "pass" for row in rows)
            picks = {row["source"] for row in rows}
            source_agreement += len(picks) == 1 and "unsure" not in picks
            preference_agreement += len({row["preference"] for row in rows}) == 1
    facts, details = [], []
    agreement = Counter()
    for q in pack["facts"]["questions"]:
        p = pairs[q["pair"]]
        e = q["evidence"]
        require(e and p[q["side"]][e["start"]:e["end"]] == e["text"], "Original sentence location mismatch")
        answers = [r["facts"][q["id"]] for r in readers]
        votes = Counter(a["verdict"] for a in answers)
        if len(votes) == 1:
            kind = "same_verdict"
        elif len(votes.keys() - {"unsure"}) == 1:
            kind = "includes_unsure"
        else:
            kind = "different_substantive_verdicts"
        agreement[kind] += 1
        fact = {"work": key["mapping"][q["pair"]]["source_id"], "sentence": e["id"], "votes": votes, "agreement": kind}
        facts.append(fact)
        details.append({**fact, "quote": e["text"], "answers": answers, "materials": p["common"]["materials"]})
    public = {"schema": "paired-essay-human-report/1", "pack_digest": pack["version"], "exports_received": count,
              "complete_reviewers": len(readers), "self_reported_unseen": sum(r["exposure"] == "unseen" for r in readers),
              "works": len(pairs), "shared_pack": True,
              "distinct_sides_used_for_human": len({m["A"] for m in key["mapping"].values()}),
              "source_identification": dict(source), "reading_preference": dict(preference),
              "quality_by_source": quality, "fairness": fairness, "pairs_eligible_for_all_reviewers": common_pairs,
              "pairs_all_approved_both_works_and_fairness": gate, "pairs_same_decided_source": source_agreement,
              "pairs_same_preference_choice": preference_agreement,
              "material_sentences": len(facts), "material_judgments": sum(sum(f["votes"].values()) for f in facts),
              "material_agreement": agreement, "material_by_sentence": facts}
    # Only the coordinator page receives comments, original sentences and per-work responses.
    blind = []
    for pid, p in pairs.items():
        m = key["mapping"][pid]
        answers = []
        for r in readers:
            row = r["blind"][pid]
            answer = {k: m.get(row[k], row[k]) for k in ("source", "preference", "ease", "structure", "flow") if k in row}
            answer.update({m[s]: row["quality" + s] for s in ("A", "B")})
            answers.append({**answer, "fairness": row["fairness"], "note": row.get("note", "")})
        blind.append({"work": m["source_id"], "materials": p["common"]["materials"], "answers": answers})
    desk = {"summary": public, "blind": blind, "facts": details,
            "readers": [{"identification": t["source_identification"], "preference": t["reading_preference"]} for t in tallies]}
    return public, desk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the anonymous receipt if it does not exist")
    parser.add_argument("--page", action="store_true", help="build the private offline coordinator page")
    args = parser.parse_args()
    pack, key = frozen(BUNDLE), frozen(RUN / "review-key.json")
    verify_key(pack, key)
    count, readers = read_receipt(pack)
    report, desk = summarize(pack, key, count, readers)
    if args.record and not PUBLIC.exists():
        write(PUBLIC, report)
    require(read(PUBLIC) == report, "Published human report differs from the replay")
    if args.page:
        template = (ROOT / "scripts/paired-human-report.template.html").read_text(encoding="utf-8")
        require(template.count("__RESULTS__") == 1, "Coordinator template missing its data")
        DESK.mkdir(parents=True, exist_ok=True)
        (DESK / "human-review-001.html").write_text(template.replace("__RESULTS__", inline(desk)), encoding="utf-8")
    print(f"{count} exports; {len(readers)} reviewers; {report['works']} paired works; {report['material_judgments']} material judgments")


if __name__ == "__main__":
    main()
