"""Independent, standard-library-only audit of every counts prompt, correction record and test decision."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter

from . import counts as c
from . import counts_infer as run
from . import counts_reader as reader
from . import counts_sensitivity as sensitivity
from . import evidence
from .catalog import DOMAINS, load_json, sha256
from .common import SEED, read
from .release import require, tensor_count


def verify_model():
    m = load_json(c.TRAINING)
    package = load_json(c.INVENTORY)
    config = load_json(c.ADAPTER / "adapter_config.json")
    weights = c.ADAPTER / "adapter_model.safetensors"
    require(
        m["base"] == config["base_model_name_or_path"] == evidence.BASE
        and m["revision"] == config["revision"] == evidence.BASE_REVISION,
        "Different student",
    )
    require(
        m["settings"]["rank"] == config["r"] == 8
        and config["peft_type"] == "LORA"
        and config["lora_alpha"] == 16
        and config["lora_dropout"] == 0.03
        and sorted(config["target_modules"])
        == sorted(["q_proj", "v_proj", "k_proj", "o_proj", "up_proj", "down_proj"]),
        "Unexpected Chinese LoRA configuration",
    )
    require(
        sha256(weights) == m["adapter_sha256"] and m["trainable"] == tensor_count(weights, 8),
        "Incorrect counts weights",
    )
    require(
        m["complete"]
        and m["seed"] == SEED
        and m["version"] == package["version"] == c.VERSION
        and package["sha256"] == m["supervision"] == sha256(c.CORPUS)
        and m["inventory"] == sha256(c.INVENTORY)
        and m["data"] == {d: package["datasets"][d] for d in DOMAINS},
        "Different count supervision",
    )
    epochs = m["epochs"]
    scores = {
        k: v["dev"]["macro"]["auc"] + 0.05 * v["dev"]["macro"]["evidence_exact"] for k, v in epochs.items()
    }
    require(
        len(scores) == 2 and m["best"] == max(sorted(scores), key=scores.get), "Wrong development selection"
    )
    return package


def verify_sft(package):
    seen = set()
    counts = Counter()
    for r in read(c.CORPUS):
        d = r["domain"]
        k = (r["case"], r["side"])
        require(
            d in DOMAINS and k not in seen and r["side"] in (0, 1) and c.fold(r["group"]) == r["fold"],
            "Incorrect supervised key or fold",
        )
        seen.add(k)
        expected = c.generate(d, r["cells"])
        require(
            r["prompt"] == expected[0] and r["target"] == expected[1] + c.CHOICES[r["side"]],
            "Evidence or outcome mismatch",
        )
        counts[d] += 1
    require(
        len(seen) == package["rows"] == 2 * package["train_pairs"]
        and all((key, 1 - label) in seen for key, label in seen)
        and all(counts[d] == package["datasets"][d]["selected"] * 2 for d in c.NAMES),
        "Training count mismatch",
    )


def check_roc(pairs):
    h = sorted(x for x, y in pairs)
    return sum(bisect_left(h, y) + bisect_right(h, y) for x, y in pairs) / (2 * len(pairs) ** 2)


def verify_domain(d, meta):
    ref, calibration, analysis = reader.resources(d)
    params = calibration["parameters"]
    n = meta["counts"]["test"]
    require(
        n == analysis["test"]["pairs"] and ref["pairs"] == meta["counts"]["train"], "Different pair totals"
    )
    for cal in params.values():
        require(
            cal["n"] == meta["counts"]["cal"]
            and cal["groups"] == meta["groups"]["cal"]
            and all(len(cal[k]) == cal["n"] and cal[k] == sorted(cal[k]) for k in c.DIRECTIONS),
            "Different calibration totals",
        )
    probabilities = {k: [] for k in reader.ENGINES}
    decisions = {k: [Counter(), Counter()] for k in reader.ENGINES}
    hold = {}
    valid = 0
    audited = 0
    annotations = Counter()
    for pred, cells, group, _ in run.checked(d):
        if pred["tag"] not in run.DIRECT or pred["split"] != "test":
            continue
        side = run.DIRECT.index(pred["tag"])
        valid += int(pred["output"]["full"]["corrections"] == 0)
        audited += int(pred["free"] is not None)
        if trace := pred["free"]:
            for direction, row in trace["lines"].items():
                require(not trace["text_exact"] or row == ["match"], "Invalid verbatim line")
                annotations.update(f"{direction}_{k}" for k in row)
        obs = reader.observed(cells, pred["output"])
        reader.statement(d, ref, cells, obs["chinese"])
        for name, item in obs.items():
            q = reader.decide(item, params[name])
            decisions[name][side][q["direction"]] += 1
            if side == 0:
                require(name not in hold, "Overlapping primary pairs")
                hold[name] = (pred["case"], group, q["p"])
            else:
                key, g, p = hold.pop(name)
                require((key, g) == (pred["case"], group), "Changed pair")
                probabilities[name].append((p, q["p"]))
    from . import counts_errors

    test = analysis["test"]
    reported = test["evidence"]["greedy"]
    require(
        all(
            annotations[f"{d}_{k}"] == reported[f"{d}_{k}"]
            for d in c.DIRECTIONS
            for k in counts_errors.FIELDS
        )
        and all(sum(reported[f"{d}_{k}"] for k in counts_errors.MODES) == audited for d in c.DIRECTIONS),
        "Incorrect diagnostics for free statements",
    )
    sensitivity.verify(test)
    parts = sensitivity.reduced(params["chinese"])
    require([p["n"] for p in parts] == test["sensitivity"]["retained"], "Calibration deletions differ")
    require(
        valid == test["evidence"]["intact"]
        and audited == 2 * min(n, run.GREEDY_CAP)
        and audited == test["evidence"]["greedy"]["n"]
        and not hold,
        "Wrong audit counts",
    )
    for name, pairs in probabilities.items():
        target = test[name]
        h, m = decisions[name]
        sq = math.fsum(x * x + (1 - y) ** 2 for x, y in pairs) / (2 * n)
        require(
            len(pairs) == n
            and math.isclose(check_roc(pairs), target["auc"], abs_tol=1e-10)
            and math.isclose(sq, target["brier"], abs_tol=1e-10),
            "Different origin evaluation",
        )
        require(
            h == target["counts"]["human"]
            and m == target["counts"]["model"]
            and math.isclose(
                (n * 2 - h["uncertain"] - m["uncertain"]) / (2 * n), target["coverage"], abs_tol=1e-10
            )
            and math.isclose(target["fpr"], h["model"] / n, abs_tol=1e-10)
            and math.isclose(target["tpr"], m["model"] / n, abs_tol=1e-10)
            and math.isclose(target["reverse"], m["human"] / n, abs_tol=1e-10),
            "Different decisions",
        )


def verify():
    package = verify_model()
    verify_sft(package)
    study = load_json(c.SUMMARY)
    require(
        study["archive"] == sha256(c.INVENTORY)
        and study["training"] == sha256(c.TRAINING)
        and set(study["domains"]) == set(c.NAMES),
        "Stale count summary",
    )
    for d in c.NAMES:
        verify_domain(d, package["datasets"][d])
    print("Chinese evidence", package["rows"], "targets", len(c.NAMES), "domains checked", flush=True)


if __name__ == "__main__":
    verify()
