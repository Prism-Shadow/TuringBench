"""Strict pairwise scoring with separate human/proxy panels and task-cluster uncertainty."""
from __future__ import annotations

from collections import defaultdict
import math
import random
from statistics import mean
from pathlib import Path

from . import diagnostics
from .io import Invalid, digest, fields, local_file, sha256, unit


def validate_pair(pair: dict, root: Path, private: dict) -> None:
    if digest(pair) != private["pair_sha256"]:
        raise Invalid("Pair changed after randomization")
    if pair["task_sha256"] != digest(private["task"]):
        raise Invalid("Task revision mismatch")
    for slot in ("A", "B"):
        for a in pair["slots"][slot]["assets"]:
            if sha256(local_file(root, a["path"])) != a["sha256"]:
                raise Invalid("Blind evidence checksum mismatch")


def vote(data: dict, pair: dict, root: Path) -> dict:
    fields(data, {"pair_sha256", "rater_id", "kind", "judge_version", "winner",
                  "quality", "confidence", "diagnostics"})
    if data["pair_sha256"] != digest(pair):
        raise Invalid("Vote belongs to a different pair/revision")
    if data["kind"] not in {"human", "model"} or data["winner"] not in {"A", "B", "tie"}:
        raise Invalid("Invalid vote kind/winner")
    for key in ("rater_id", "judge_version"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise Invalid(f"Missing {key}")
    fields(data["quality"], {"A", "B"})
    unit(data["quality"]["A"], "quality A")
    unit(data["quality"]["B"], "quality B")
    unit(data["confidence"], "confidence")
    if not isinstance(data["diagnostics"], list):
        raise Invalid("Diagnostics must be a list")
    for item in data["diagnostics"]:
        diagnostics.validate(item, pair, root)
    return data


def score(pair: dict, private: dict, votes: list[dict], root: Path,
          quality_result: dict, *, panel: str, min_raters: int = 3) -> dict:
    validate_pair(pair, root, private)
    if panel not in {"human", "model"} or type(min_raters) is not int or min_raters < 1:
        raise Invalid("Invalid panel configuration")
    if panel == "human" and min_raters < 3 and not pair["fixture_only"]:
        raise Invalid("Official human reports require at least three independent raters")
    seen, selected = set(), []
    for item in votes:
        vote(item, pair, root)
        key = (item["kind"], item["rater_id"])
        if key in seen:
            raise Invalid("Duplicate rater for this pair; repeat calls are not independent votes")
        seen.add(key)
        if item["kind"] == panel:
            selected.append(item)
    if len(selected) < min_raters:
        raise Invalid(f"Insufficient independent {panel} votes")
    if not isinstance(quality_result.get("passed"), bool):
        raise Invalid("Missing objective quality gate result")
    slot = private["candidate_slot"]
    other = "B" if slot == "A" else "A"
    h = mean(0.5 if v["winner"] == "tie" else float(v["winner"] == slot) for v in selected)
    q = mean(v["quality"][slot] for v in selected)
    qr = mean(v["quality"][other] for v in selected)
    threshold = private["task"]["quality_threshold"]
    gate = quality_result["passed"] and q >= threshold
    return {"schema_version": "1.0", "status": "fixture_only" if pair["fixture_only"] else "scored",
            "task_id": pair["task_id"], "source_group": private["task"]["source_group"],
            "domain": pair["domain"], "split": pair["split"], "pair_sha256": digest(pair),
            "producer_id": private["candidate_producer"]["id"], "panel": panel,
            "n_raters": len(selected), "human_likeness": h, "quality": q,
            "reference_quality": qr, "quality_passed": gate, "reward": h if gate else 0.0,
            "human_turing_rate": h if panel == "human" else None,
            "diagnostics": [d for v in selected for d in v["diagnostics"] if d["slot"] == slot],
            "interpretation": "Pairwise selection rate, not a calibrated probability of authorship; 0.5 is chance."}


def aggregate(records: list[dict], expected_tasks: list[str], *, seed: int = 20261203,
              bootstrap_samples: int = 2000, allow_fixtures: bool = False) -> dict:
    if not records or not expected_tasks or len(set(expected_tasks)) != len(expected_tasks):
        raise Invalid("A nonempty, unique expected task manifest is mandatory")
    groups = defaultdict(list)
    pair_ids = set()
    for row in records:
        if row.get("status") != "scored" and not (allow_fixtures and row.get("status") == "fixture_only"):
            raise Invalid("Unscored/fixture evidence cannot enter an official report")
        if row["pair_sha256"] in pair_ids:
            raise Invalid("Duplicate comparison in aggregate")
        pair_ids.add(row["pair_sha256"])
        for k in ("human_likeness", "quality", "reward"):
            unit(row[k], k)
        groups[row["task_id"]].append(row)
    if set(groups) != set(expected_tasks):
        raise Invalid("Incomplete or unexpected task coverage; refusing denominator shrinkage")
    for key in ("panel", "split", "producer_id"):
        if len({r[key] for r in records}) != 1:
            raise Invalid(f"Do not aggregate different {key} values")
    means = {}
    domain_groups = defaultdict(list)
    source_groups = defaultdict(list)
    for tid, rows in groups.items():
        if len({r["domain"] for r in rows}) != 1 or len({r["source_group"] for r in rows}) != 1:
            raise Invalid("Inconsistent task metadata")
        means[tid] = {k: mean(r[k] for r in rows) for k in ("human_likeness", "quality", "reward")}
        domain_groups[rows[0]["domain"]].append(tid)
        source_groups[(rows[0]["domain"], rows[0]["source_group"])].append(tid)
    by_domain = {d: {k: mean(means[t][k] for t in tids) for k in means[tids[0]]}
                 for d, tids in domain_groups.items()}
    overall = {k: mean(d[k] for d in by_domain.values()) for k in ("human_likeness", "quality", "reward")}
    # Stratified source-cluster bootstrap. Repeated votes/trials never expand task N.
    rng = random.Random(seed)
    draws = []
    if bootstrap_samples < 100:
        raise Invalid("At least 100 bootstrap draws are required")
    clusters = {d: [ts for (domain, _), ts in source_groups.items() if domain == d] for d in by_domain}
    adequate = all(len(cs) >= 2 for cs in clusters.values())
    if adequate:
        for _ in range(bootstrap_samples):
            ds = []
            for cs in clusters.values():
                sampled = [t for c in rng.choices(cs, k=len(cs)) for t in c]
                ds.append(mean(means[t]["reward"] for t in sampled))
            draws.append(mean(ds))
        draws.sort()
    return {"status": "fixture_only" if any(r["status"] == "fixture_only" for r in records) else "scored",
            "panel": records[0]["panel"], "n_tasks": len(groups), "n_pairs": len(records),
            "macro_domain_mean": overall, "by_domain": by_domain,
            "reward_ci95": [draws[int(.025 * (len(draws) - 1))], draws[int(.975 * (len(draws) - 1))]] if draws else None,
            "uncertainty_note": "Stratified source-cluster bootstrap" if adequate else "Too few independent source groups per domain for an interval",
            "seed": seed, "bootstrap_samples": bootstrap_samples}


def elo(contests: list[dict], *, initial: float = 1000, k: float = 24) -> dict:
    """Ordered pairwise Elo; never a rescaling of a style classifier score."""
    ratings: dict[str, float] = {}
    seen = set()
    for c in contests:
        fields(c, {"id", "a", "b", "a_score"})
        if c["id"] in seen or c["a"] == c["b"]:
            raise Invalid("Duplicate or self contest")
        seen.add(c["id"])
        s = unit(c["a_score"], "a_score")
        a, b = ratings.setdefault(c["a"], initial), ratings.setdefault(c["b"], initial)
        expected = 1 / (1 + 10 ** ((b - a) / 400))
        ratings[c["a"]], ratings[c["b"]] = a + k * (s - expected), b - k * (s - expected)
    return {"ratings": ratings, "initial": initial, "k": k, "n_contests": len(contests),
            "ordered_contest_sha256": digest(contests), "note": "Relative to this opponent pool; order-dependent."}
