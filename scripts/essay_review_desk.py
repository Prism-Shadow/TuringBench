"""Build a real offline review page, validate an export, or register it without double counting."""
import argparse
import json
from pathlib import Path
import sys

from run_essay_paired import ROOT, RUN, frozen, immutable, digest, Invalid, read
from turingbench.paired_review import make_pack, validate


DESK = ROOT/"private/essay-paired-003"
BUNDLE = RUN/"review-pack.json"


def inline(data):
    return json.dumps(data,ensure_ascii=False).replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")


def build():
    if BUNDLE.exists():
        pack = frozen(BUNDLE)
        key = frozen(RUN/"review-key.json")
        if key["version"] != pack["version"]:
            raise Invalid("Review key mismatch")
    else:
        if DESK.exists() or (RUN/"review-key.json").exists():
            raise Invalid("Existing reviewer files require their original bundle")
        plan = frozen(RUN/"plan.json")
        data = frozen(RUN/"dataset.json",plan["dataset_digest"])
        rows = {p.stem:frozen(p) for p in (RUN/"fresh/results").glob("*.json")}
        if len(rows)!=len(data["fresh"]):
            raise Invalid("Missing planned results")
        pack,key = make_pack(digest(plan),data["fresh"],rows)
        immutable(RUN/"review-key.json",{"version":pack["version"],"mapping":key})
        immutable(BUNDLE,pack)
    DESK.mkdir(exist_ok=True,parents=True)
    template = (ROOT/"scripts/paired-review.template.html").read_text(encoding="utf-8")
    if template.count("__BLIND_PACK__") != 1:
        raise Invalid("Blind template missing payload")
    (DESK/"materials.js").write_text("window.reviewMaterials = "+inline(pack["facts"])+";\n",encoding="utf-8")
    (DESK/"index.html").write_text(template.replace("__BLIND_PACK__",inline(
        {"version":pack["version"],**pack["blind"]})),encoding="utf-8")
    (DESK/"available.js").write_text("window.turingBenchDeskReady = true;\n",encoding="utf-8")
    return {"page":str(DESK/"index.html"),"pairs":len(pack["blind"]["pairs"]),
            "questions":len(pack["facts"]["questions"]),"version":pack["version"]}


def receive(review,pack,base):
    summary = validate(review,pack)
    # Hash the alias for a portable directory. Every snapshot remains immutable.
    folder = base/pack["version"]/digest(summary["reviewer"])
    target = folder/(summary["review_digest"]+".json")
    if target.exists():
        frozen(target,summary["review_digest"])
        return {**summary,"registered":"already_received"}
    for f in folder.glob("*.json"):
        old = frozen(f)
        if old["locked"] and (not review["locked"] or any(old[k]!=review[k] for k in ("blind","exposure","sealed_at"))):
            raise Invalid("This alias already has locked blind judgments for this pack")
    immutable(target,review)
    return {**summary,"registered":"snapshot_saved","reviewer_unit":"one alias per pack"}


def score(review,pack,key):
    """One sealed reviewer. Seen/recognized/uncertain exposure never enters blind accuracy."""
    summary = validate(review,pack)
    if not review["locked"] or key["version"]!=pack["version"]:
        raise Invalid("Scoring needs a sealed review and the coordinator's matching key")
    pool = []
    eligible, guesses, correct, undecided = 0, 0, 0, 0
    preferences = {"human":0,"ai":0,"tie":0,"unsure":0}
    for pair,answer in review["blind"].items():
        if review["exposure"]!="unseen" or answer["familiar"]!="none":
            continue
        eligible += 1
        mapping = key["mapping"][pair]
        choice = answer["source"]
        if choice=="unsure":
            undecided += 1
        else:
            guesses += 1
            correct += int(mapping[choice]=="human")
        pick=answer["preference"]
        preferences[mapping[pick] if pick in ("A","B") else pick] += 1
        if answer["qualityA"]==answer["qualityB"]=="pass" and answer["fairness"]=="fair":
            pool.append(pair)
    return {**summary,"source_identification":{"eligible_pairs":eligible,"decided":guesses,"correct":correct,
            "undecided":undecided,"decided_accuracy":correct/guesses if guesses else None},
            "reading_preference":preferences,"both_quality_and_fairness_approved_eligible_pairs":len(pool),
            "independent_reviewers":1}


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    sub.add_parser("build")
    for cmd in ("validate","receive","score"):
        sub.add_parser(cmd).add_argument("file",type=Path)
    args=ap.parse_args()
    if args.action=="build":
        value=build()
    else:
        review,pack=read(args.file),frozen(BUNDLE)
        if args.action=="score":
            value=score(review,pack,frozen(RUN/"review-key.json"))
        elif args.action=="receive":
            value=receive(review,pack,RUN/"human-reviews")
        else:
            value=validate(review,pack)
    print(json.dumps(value,ensure_ascii=False))
