"""Post-training perturbation tests and checks for disagreement with descriptive observations."""

import argparse

from core import (
    EN,
    HAN,
    OUT,
    dump,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    save_rows,
    sha,
    size,
)
from corpus import DOCS, MATCHED
from measurement import probability, summary
from supervision import REFERENCES, SYSTEM
from supplement import SUP

RESULTS = OUT / "results"


def update_details():
    from discriminator import warnings

    results = {}
    for name, folder, path in [("main", RESULTS, DOCS), ("additional", SUP, SUP / "documents.jsonl.gz")]:
        docs = index(path)
        checks = index(folder / "native_check.jsonl")
        details = index(folder / "test_details.jsonl.gz")
        predictions = index(folder / "full_test.jsonl")
        require(set(details) == set(checks) == set(predictions), "audit input mismatch")
        for key, d in details.items():
            r = docs[key]
            require(d["p_ai"] == predictions[key]["p_ai"], "prediction drift")
            conflict, message = warnings(
                dict(lang=r["lang"], units=r["units"], observations=d["evidence"]), checks[key], d["p_ai"]
            )
            d.update(warning=message, leading_cues_conflict=conflict)
        save_rows(folder / "test_details.jsonl.gz", details.values())
        results[name] = dict(
            documents=len(details),
            conflicts=sum(r["leading_cues_conflict"] for r in details.values()),
            positive_prediction_conflicts=sum(
                r["leading_cues_conflict"] and r["p_ai"] >= 0.5 for r in details.values()
            ),
            decisions_disagree=sum(not r["label_agrees_with_p"] for r in checks.values()),
            conflicts_ids=sorted(r["id"] for r in details.values() if r["leading_cues_conflict"]),
        )
    save(RESULTS / "cue_alignment.json", results)
    print("disagreement", results["main"]["conflicts"], results["additional"]["conflicts"])


def units_only(text, lang):
    if lang == "zh":
        return "".join(HAN.findall(text))
    return " ".join(word.lower() for word in EN.findall(text))


def units_probe():
    from discriminator import article
    from model import ADAPTER, CALIBRATION, open_adapter, predict, seed_all

    seed_all()
    cal = load(CALIBRATION)
    require(
        cal["weights_sha256"] == hash_file(ADAPTER / "adapter_model.safetensors")
        and cal["reference_sha256"] == hash_file(REFERENCES)
        and cal["system_sha256"] == sha(SYSTEM),
        "model mismatch",
    )
    data = [d for d in read(MATCHED) if d["split"] == "test"] + list(read(SUP / "matched.jsonl.gz"))
    original = {**index(RESULTS / "matched_test.jsonl"), **index(SUP / "matched_test.jsonl")}
    require(len(original) == len(data), "matched input mismatch")
    local, tok = open_adapter()
    refs = load(REFERENCES)
    requests = {}
    linked = {}
    for d in data:
        t = units_only(d["text"], d["lang"])
        require(size(t, d["lang"]) == d["units"], "changed lengths")
        row = article(t, tok, refs)
        require(row["lang"] == d["lang"] and row["units"] == d["units"], "unsupported text")
        requests[row["id"]] = {k: row[k] for k in ("id", "prompt", "supervised_analysis")}
        linked[d["id"]] = row["id"]
    scores = predict(local, tok, list(requests.values()), budget=7400)
    ids = {r["id"] for r in read(SUP / "matched.jsonl.gz")}
    rows = []
    for r in data:
        base = original[r["id"]]
        require(base["text_sha256"] == r["text_sha256"], "different original")
        rec = {
            k: r[k] for k in ("id", "pair_id", "source_id", "group", "domain", "track", "lang", "y", "units")
        }
        rec.update(
            p_ai=base["p_ai"],
            p_units=probability(scores[linked[r["id"]]]["margin"], cal["matched"]),
            wave="additional" if r["id"] in ids else "main",
        )
        rows.append(rec)
    save_rows(RESULTS / "units_probe.jsonl.gz", rows)
    output = {}
    for label, s in [
        ("main", [r for r in rows if r["wave"] == "main"]),
        ("all_astra", [r for r in rows if r["track"] == "astra"]),
        ("main_zh", [r for r in rows if r["wave"] == "main" and r["lang"] == "zh"]),
        ("main_en", [r for r in rows if r["wave"] == "main" and r["lang"] == "en"]),
    ]:
        result = summary(s, ["p_ai", "p_units"], 1000)
        result["flips"] = sum((r["p_ai"] >= 0.5) != (r["p_units"] >= 0.5) for r in s)
        output[label] = result
        print(label, dump(result["methods"]["p_units"]), result["flips"], flush=True)
    save(RESULTS / "units_probe.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--messages-only", action="store_true")
    a = p.parse_args()
    update_details()
    if not a.messages_only:
        units_probe()
