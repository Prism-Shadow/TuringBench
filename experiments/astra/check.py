"""End-to-end dataset and result verification. Does not require access to the network."""

import argparse
import math
from collections import Counter, defaultdict

from analysis import RESULTS
from core import (
    CODEX,
    DATA,
    OUT,
    SOURCES,
    SPLITS,
    WORK,
    dump,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    sha,
)
from corpus import DOCS, MATCHED, PAIRS, integrity, strict_cut
from engine import MEDIUM
from evidence import evidence, extract, fold, report
from generation import feedback_input
from measurement import probability, score
from overlap import check as passage_check
from supervision import (
    REFERENCES,
    SFT,
    STATS,
    TEXT_LABELS,
    target,
    user_turn,
    view_path,
)


def dataset():
    source = index(SOURCES)
    writers = index(DATA / "accepted_writers.jsonl.gz")
    full = index(DOCS)
    pairs = index(PAIRS)
    integrity(list(full.values()), list(pairs.values()))
    require(set(pairs) == {x["pair_id"] for x in read(MATCHED)}, "missing exact-length probes")
    scopes = defaultdict(set)
    for d in full.values():
        r = source[d["source_id"]]
        for key in ("lang", "split", "domain", "group", "scope"):
            require(d[key] == r[key], "source link drift")
        if d["y"]:
            w = writers[d["receipt_id"]]
            require(
                d["text"] == w["text"] and d["model"] == w["model"] and w["source_id"] == r["id"],
                "wrong writer",
            )
        else:
            require(d["text"] == r["text"] and r["year"] < 2022, "historical text mismatch")
        scopes[d["group"]].add(d["split"])
    require(all(len(v) == 1 for v in scopes.values()), "group crosses splits")
    require(sum(d["model"] == CODEX for d in full.values()) == 60, "session count")
    require(sum(d["model"] == MEDIUM for d in full.values()) > 0, "no holdout")
    blocked = set(load(DATA / "source_quarantine.json")["excluded_source_ids"])
    require(not blocked.intersection({r["source_id"] for r in full.values()}), "quarantine not enforced")
    checked = passage_check(list(full.values()))
    require(checked == load(DATA / "passage_audit.json") and checked["longest"] < 80, "passage drift")
    for request in read(feedback_input()):
        sid = request["source_id"]
        require(source[sid]["split"] == "train" and sid not in blocked, "critique split")
        require(request["parent_sha256"] == writers[request["parent_id"]]["text_sha256"], "critique parent")
    refs = load(REFERENCES)
    oof = load(STATS)
    all_metrics = index(DATA / "metrics.jsonl.gz")
    matched = index(MATCHED)
    require(len(matched) == 2 * len(pairs), "bad matched size")
    for rnd in matched.values():
        p = pairs[rnd["pair_id"]]
        a, b = full[p["human_id"]], full[p["ai_id"]]
        parent = (a, b)[rnd["y"]]
        n = min(a["units"], b["units"], 500 if a["lang"] == "zh" else 280)
        require(
            rnd["units"] == n and rnd["text"] == strict_cut(parent["text"], parent["lang"], n),
            "bad matched copy",
        )
    manifest = load(SFT / "manifest.json")
    require(manifest["thinking"] and manifest["reference_sha256"] == hash_file(REFERENCES), "reference drift")
    verified = 0
    for view, table in (("full", full), ("matched", matched)):
        for split in SPLITS:
            ids = {k for k, d in table.items() if d["split"] == split}
            rows = index(view_path(split, view))
            require(set(rows) == ids, "supervision count")
            require(
                hash_file(view_path(split, view)) == manifest["by_split"][view + "-" + split]["sha256"],
                "SFT changed",
            )
            if view == "full":
                blind = index(DATA / f"blind/{split}.jsonl.gz")
                require(
                    set(blind) == ids
                    and all(
                        set(r) == {"id", "text"} and r["text"] == table[k]["text"] for k, r in blind.items()
                    ),
                    "label leaked into blind inputs",
                )
            weights = Counter()
            for k, r in rows.items():
                item = table[k]
                require(item["text_sha256"] == r["text_sha256"] == sha(item["text"]), "doc drift")
                require(r["answer"] == TEXT_LABELS[item["y"]], "wrong target label")
                x = extract(item["text"], item["lang"])[0]
                require(x == all_metrics[k]["x"], "unverifiable observations")
                bank = oof[str(fold(item["group"]))] if split == "train" else refs
                reference = bank[item["lang"]]
                require(item["group"] not in reference["training_groups"], "self reference")
                computed = evidence(reference, x)
                for key, value in computed.items():
                    require(r[key] == value, "reference mismatch")
                cues = computed["observations"]
                require(
                    user_turn(item["text"], cues) in r["prompt"]
                    and r["prompt"].endswith("<|im_start|>assistant\n"),
                    "wrong chat",
                )
                require(
                    target(cues) == r["supervised_analysis"]
                    and r["supervised_analysis"].startswith("<think>\n"),
                    "not grounded",
                )
                require(
                    item["source_id"] not in r["prompt"] and item["id"] not in r["prompt"],
                    "input reveals dataset ID",
                )
                weights[r["source_id"], r["y"]] += r["source_weight"]
                verified += 1
            require(all(math.isclose(val, 1.0) for val in weights.values()), "unbalanced training weights")
    return dict(
        documents=len(full),
        groups=len(scopes),
        pairs=len(pairs),
        blind_prompts=len(full),
        supervised_examples=verified,
        full_session_outputs=sum(x["model"] == CODEX for x in full.values()),
        cross_fold_overlaps_80_or_more=0,
        independent_measurements=verified * 25,
        held_out_body_writer=MEDIUM,
    )


def result_check():
    model = OUT / "model"
    stats = load(RESULTS / "metrics.json")
    cfg = load(model / "training.json")
    cal = load(model / "calibration.json")
    require(
        cal["weights_sha256"]
        == hash_file(model / "adapter/adapter_model.safetensors")
        == cfg["selected"]["weights_sha256"],
        "weight mismatch",
    )
    require(
        cfg["enable_thinking"]
        and cfg["trained_sequences"] > 0
        and len(cfg["history"]) == cfg["recipe"]["epochs"],
        "incomplete training",
    )
    require(
        hash_file(SFT / "manifest.json") == cfg["sft_sha256"]
        and hash_file(REFERENCES) == cal["reference_sha256"],
        "configuration changed",
    )
    for view, source in (("full", DOCS), ("matched", MATCHED)):
        cases = list(read(RESULTS / f"{view}_test.jsonl"))
        require(
            {r["id"] for r in cases} == {r["id"] for r in read(source) if r["split"] == "test"},
            "test coverage",
        )
        require(cal[view]["split"] == "cal", "wrong calibrator")
        for c in cases:
            require(
                math.isclose(c["p_ai"], probability(c["margin"], cal[view]), abs_tol=1e-7), "bad probability"
            )
        for field in stats["methods"]:
            require(score(cases, field) == stats[view]["all"]["methods"][field], "score mismatch")
    require(abs(stats["matched"]["all"]["methods"]["p_length"]["auc"] - 0.5) < 0.00001, "length shortcut")
    native = index(RESULTS / "native_check.jsonl")
    details = index(RESULTS / "test_details.jsonl.gz")
    docs = index(DOCS)
    assert_ids = {r["id"] for r in docs.values() if r["split"] == "test"}
    require(set(native) == set(details) == assert_ids, "missing native decoding")
    for k, v in details.items():
        doc = docs[k]
        for cue in v["evidence"]:
            for quote in cue["examples"]:
                require(doc["text"][quote["start"] : quote["end"]] == quote["quote"], "quote drift")
        require(v["analysis"] == report(v["evidence"]), "report drift")
        require(native[k]["verified"] == (v["source"].startswith("Qwen3")), "fallback not disclosed")
    return dict(
        training_epochs=len(cfg["history"]),
        selected_epoch=cfg["selected"]["epoch"],
        verified_free_decodes=sum(r["verified"] for r in native.values()),
        native_outputs=len(native),
        score_tables_checked=2 * len(stats["methods"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-only", action="store_true")
    args = p.parse_args()
    results = dataset()
    if not args.dataset_only:
        results.update(result_check())
    save(WORK / "data_check.json" if args.dataset_only else RESULTS / "verification.json", results)
    print(dump(results))
