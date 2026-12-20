"""Verify the local handoff and bundle research data without publishing anything."""

import gzip
import re
from collections import Counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from core import (
    CODEX,
    DATA,
    HERE,
    OUT,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    sha,
    write,
)
from corpus import DOCS, PAIRS, integrity
from measurement import probability, score
from supervision import view_path
from supplement import PLAN, RECEIPTS, SUP

RESULTS = OUT / "results"


def check_external():
    from external import plan

    planned, members, inputs = plan()
    scores = list(read(RESULTS / "external_predictions.jsonl.gz"))
    cal = load(OUT / "model/calibration.json")["matched"]
    seen = {}
    require(len(scores) == len(members) == 2 * planned["accepted_pairs"], "cross-genre count")
    for r, expected in zip(scores, members):
        require({k: r[k] for k in expected} == expected and "text" not in r, "unexpected data in export")
        require(r["p_ai"] == probability(r["margin"], cal), "cross-genre calibration changed")
        prior = seen.setdefault(r["text_sha256"], r["p_ai"])
        require(prior == r["p_ai"], "same payload has several scores")
    require(set(inputs) == set(seen), "missing input")
    for task, m in load(RESULTS / "external.json")["stats"].items():
        grouped = {k: [r for r in scores if r["task"] == task and r["track"] == k] for k in m["eligible"]}
        common = set.intersection(*[{r["source_id"] for r in s} for s in grouped.values()])
        for scope, values in m.items():
            for key, stats in values.items():
                sub = [r for r in grouped[key] if scope == "eligible" or r["source_id"] in common]
                require(
                    score(sub, "p_ai") == stats["methods"]["p_ai"] and len(sub) == stats["documents"],
                    "cross-genre score issue",
                )
    return planned["accepted_pairs"]


def check_bundle():
    import json

    import numpy as np
    from bs4 import BeautifulSoup
    from safetensors import safe_open

    docs = index(SUP / "all-documents.jsonl.gz")
    pairs = index(SUP / "all-pairs.jsonl")
    extra = index(SUP / "pairs.jsonl")
    integrity(list(docs.values()), list(pairs.values()))
    main = index(DOCS)
    expected = set(main) | {x["ai_id"] for x in extra.values()}
    require(set(docs) == expected and all(main[k] == docs[k] for k in main), "pooled article mismatch")
    require(set(pairs) == set(index(PAIRS)) | set(extra), "pooled pairs mismatch")
    require(
        all(p["split"] == "test" and p["track"] == "astra" for p in extra.values()),
        "non-test supplementary record",
    )
    reviewed = index(SUP / "pairs-reviewed.jsonl")
    dropped = {r["id"] for r in load(SUP / "topic-exceptions.json")["removed"]}
    require(set(reviewed) == set(pairs) - dropped, "topic selection error")
    require(
        len(index(SUP / "astra-102-pairs.jsonl.gz")) == sum(r["model"] == CODEX for r in docs.values()),
        "session count",
    )
    receipts = {**index(DATA / "astra_session.jsonl"), **index(RECEIPTS)}
    for d in docs.values():
        if d["model"] == CODEX:
            orig = receipts[d["receipt_id"]]
            require(
                orig["text_sha256"] == d["text_sha256"] == sha(orig["text"])
                and orig["source_id"] == d["source_id"],
                "bad receipt",
            )
    flat = index(DATA / "train_prompt_completion.jsonl.gz")
    train = [row for v in ("full", "matched") for row in read(view_path("train", v))]
    require(len(flat) == len(train), "train set length changed")
    held = {d["source_id"] for d in docs.values() if d["split"] != "train"}
    for r in train:
        q = flat[r["id"]]
        require(
            q["prompt"] == r["prompt"]
            and q["completion"] == r["supervised_analysis"] + r["answer"] + "<|im_end|>"
            and q["weight"] == r["source_weight"]
            and q["source_id"] not in held,
            "training content drift",
        )
    cfg = load(OUT / "model/training.json")
    cal = load(OUT / "model/calibration.json")
    adapter = OUT / "model/adapter/adapter_model.safetensors"
    require(
        hash_file(adapter)
        == cal["weights_sha256"]
        == cfg["selected"]["weights_sha256"]
        == load(PLAN)["weights_sha256"],
        "different model versions",
    )
    with safe_open(str(adapter), framework="numpy") as tensors:
        total = 0
        for name in tensors.keys():
            arr = tensors.get_tensor(name)
            require(np.isfinite(arr).all(), "nonfinite adapter")
            total += arr.size
    require(total == cfg["trainable"], "adapter contains wrong number of parameters")
    for device in ("cpu", "cuda"):
        test = load(RESULTS / f"portable_{device}.json")
        require(
            hash_file(OUT / "detector-kit.zip") == test["zip_sha256"]
            and test["scores"]["local"] == test["scores"]["standalone"],
            "kit changed",
        )
    for f in (OUT / "detector-kit/code").glob("*.py"):
        require(hash_file(HERE / f.name) == hash_file(f), "changed kit code")
    for view in ("full", "matched"):
        test = list(read(SUP / f"{view}_test.jsonl"))
        require(len(test) == 2 * len(extra), "incomplete supplement")
        for r in test:
            require(r["p_ai"] == probability(r["margin"], cal[view]), "wrong supplemental score")
        require(
            score(test, "p_ai")
            == load(SUP / "metrics.json")["metrics"]["additional"][view]["methods"]["p_ai"],
            "additional result drift",
        )
    for folder in (RESULTS, SUP):
        checks = index(folder / "native_check.jsonl")
        details = index(folder / "test_details.jsonl.gz")
        predictions = index(folder / "full_test.jsonl")
        require(set(checks) == set(details) == set(predictions), "missing verification")
        for k, r in details.items():
            require(predictions[k]["p_ai"] == r["p_ai"] and "leading_cues_conflict" in r, "display mismatch")
            for cue in r["evidence"]:
                for quote in cue["examples"]:
                    require(docs[k]["text"][quote["start"] : quote["end"]] == quote["quote"], "quote drift")
    viewers = {}
    for f, n in [
        ("all-2145", len(pairs)),
        ("astra-102", len(receipts)),
        ("dataset", len(pairs) - len(extra)),
        ("astra-60", len(receipts) - len(extra)),
    ]:
        soup = BeautifulSoup((OUT / (f + ".html")).read_bytes().decode("utf8"), "html.parser")
        v = json.loads(soup.find("script", id="data").string)
        require(len(v["pairs"]) == n, "viewer pair count")
        require(set(v["docs"]) == {p[k] for p in v["pairs"] for k in ("a", "b")}, "viewer linkage")
        for k, d in v["docs"].items():
            require(
                sha(d["text"]) == d["sha"] == docs[k]["text_sha256"]
                and bool(d["score"]) == (docs[k]["split"] == "test"),
                "viewer text/score drift",
            )
        viewers[f] = n
    for path in [
        OUT / "REPORT.md",
        OUT / "README.md",
        DATA / "README.md",
        RESULTS / "external.md",
        OUT / "detector-kit/README.md",
    ]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text("utf8")):
            require((path.parent / link).is_file(), "broken link: " + link)
    return dict(
        documents=len(docs),
        pairs=len(pairs),
        topic_review_subset=len(reviewed),
        by_model=Counter(r["model"] or "historical" for r in docs.values()),
        train=len(flat),
        adapter_parameters=total,
        viewers=viewers,
        standalone_verified=["cpu", "cuda"],
        external_pairs=check_external(),
    )


def archive(dest, files, base):
    temp = dest.with_suffix(".partial")
    want = {f.relative_to(base).as_posix(): hash_file(f) for f in files}
    manifest = "".join(f"{digest}  {label}\n" for label, digest in sorted(want.items()))
    with ZipFile(temp, "w") as z:
        for label in sorted(want):
            f = base / label
            content = f.read_bytes()
            if label.endswith(".gz"):
                gzip.decompress(content)
            info = ZipInfo(label, date_time=(2026, 12, 20, 0, 0, 0))
            z.writestr(info, content, compress_type=ZIP_STORED if label.endswith(".gz") else ZIP_DEFLATED)
        z.writestr(ZipInfo("SHA256SUMS", date_time=(2026, 12, 20, 0, 0, 0)), manifest)
    with ZipFile(temp) as z:
        require(
            z.testzip() is None and all(sha(z.read(name)) == digest for name, digest in want.items()),
            "corrupt bundle",
        )
    temp.replace(dest)
    print(dest.name, len(want), dest.stat().st_size, hash_file(dest))


def finish():
    receipt = check_bundle()
    save(RESULTS / "final-verification.json", receipt)
    print(receipt)
    data_files = [
        f
        for sub in ("data", "supplement", "results", "examples")
        for f in (OUT / sub).rglob("*")
        if f.is_file()
    ]
    data_files.extend(
        OUT / name
        for name in (
            "README.md",
            "REPORT.md",
            "METHOD.md",
            "dataset.html",
            "all-2145.html",
            "astra-60.html",
            "astra-102.html",
        )
    )
    archive(OUT / "dataset-local.zip", data_files, OUT)
    archive(OUT / "experiment-code.zip", [p for p in HERE.iterdir() if p.suffix in (".py", ".md")], HERE)
    permanent = [
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and p != OUT / "SHA256SUMS"
        and p.relative_to(OUT).parts[0] != "work"
        and "__pycache__" not in p.parts
        and not p.name.endswith(".partial")
    ]
    write(
        OUT / "SHA256SUMS",
        "".join(f"{hash_file(f)}  {f.relative_to(OUT).as_posix()}\n" for f in sorted(permanent)),
    )
    for line in (OUT / "SHA256SUMS").read_text("utf8").splitlines():
        hashval, label = line.split("  ", 1)
        require(hash_file(OUT / label) == hashval, "manifest mismatch")
    print("verified files", len(permanent))


if __name__ == "__main__":
    finish()
