"""Offline integrity checks for the published evidence, deltas and reproducibility code."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys

from . import evidence
from .catalog import ARTIFACTS, CORE, DATA, DOMAINS, RESULTS, load_json, schema, sha256
from .common import RELEASE, ROOT
from .writing import TEXT_DOMAINS

MANIFEST = RELEASE / "SHA256SUMS"
PARTS = ("src/turingbench/origin", "research/origin24")
EXPLICIT = ("01_domains/domains.csv", "01_domains/domains.xlsx", "pyproject.toml", "uv.lock")
LIMIT = 90 * 1024 * 1024


def require(ok, why):
    if not ok:
        raise ValueError(why)


def files(root=ROOT):
    """Select shared release files; never traverse a private research workspace."""
    found = set(EXPLICIT)
    for name in PARTS:
        base = root / name
        require(base.is_dir(), f"Missing directory: {name}")
        for p in base.rglob("*"):
            rel = p.relative_to(root)
            if p.is_dir() or p.name == "SHA256SUMS" or "__pycache__" in rel.parts:
                continue
            require(
                not set(rel.parts) & {"raw", "private", "work", "logs", "outputs"}
                and not p.name.endswith(".inspect.ndjson"),
                "Unexpected private directory in release",
            )
            require(
                p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),
                "Unexpected link",
            )
            if p.suffix in {".tmp", ".part", ".pyc", ".pyo"}:
                continue
            found.add(rel.as_posix())
    for p in (root / "tests").glob("test_origin24*.py"):
        found.add(p.relative_to(root).as_posix())
    return sorted(found)


def checksums(root=ROOT):
    for name in files(root):
        path = root / name
        require(path.stat().st_size < LIMIT, "An artifact is too large for this distribution")
        require("\n" not in name and "\r" not in name, "Unexpected inventory name")
        yield f"{sha256(path)}  {name}\n"


def verify_hashes():
    # Derive names locally instead of opening paths taken from a potentially untrusted manifest.
    expected = MANIFEST.read_text(encoding="utf-8").splitlines(keepends=True)
    actual = list(checksums())
    if expected != actual:
        edited = set(expected) ^ set(actual)
        names = sorted({line.strip()[66:] for line in edited})
        raise ValueError(f"Release changed, missing, or incomplete. Check {names[:12]}")
    print("SHA-256", len(actual), "files", flush=True)


def tensor_count(path, rank):
    """Validate safetensors headers and the LoRA parameter budget without executing a model."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        require(0 < size < 4_000_000, "Unexpected header length")
        values = json.loads(f.read(size))
    payload = path.stat().st_size - 8 - size
    required = {"F32": 4, "BF16": 2, "F16": 2}
    count = 0
    positions = []
    modules = {}
    for key, value in values.items():
        if key == "__metadata__":
            continue
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", key)
        require(match and value["dtype"] in required, f"Unexpected parameter: {key}")
        name, side = match.groups()
        shape = value["shape"]
        require(
            len(shape) == 2 and min(shape) > 0 and shape[int(side == "B")] == rank, "Unexpected adapter shape"
        )
        n = math.prod(shape)
        start, end = value["data_offsets"]
        require(end - start == n * required[value["dtype"]], "Incorrect tensor byte count")
        positions.append((start, end))
        modules.setdefault(name, set()).add(side)
        count += n
    offset = 0
    for start, end in sorted(positions):
        require(start == offset, "Non-contiguous weight payload")
        offset = end
    require(
        count > 0 and offset == payload and all(q == {"A", "B"} for q in modules.values()), "Incomplete LoRA"
    )
    return count


def training(direct, windows=False, *, archive=False):
    if archive:
        from . import archive_reader, archive_supervision, segments
        from . import archive_set as arc

        spec = load_json(arc.MODEL / "training.json")
        location = arc.ADAPTER
        require(
            direct
            and not windows
            and spec["version"] == segments.VERSION
            and spec["experiment"] == arc.VERSION,
            "Incompatible archived reader",
        )
        require(
            spec["selection"] == sha256(arc.SELECTION) and spec["overlap"] == sha256(arc.REPEATS),
            "Stale historical controls",
        )
        archive_supervision.package(verify=True, trained=True)
    elif windows:
        from . import passages

        spec = load_json(ARTIFACTS / "training-passages.json")
        location = passages.MODEL
        require(spec["version"] == passages.VERSION, "Incompatible passage supervision")
    else:
        spec = load_json(ARTIFACTS / ("training-direct.json" if direct else "training.json"))
        location = ARTIFACTS / ("direct" if direct else "adapter")
    cfg = load_json(location / "adapter_config.json")
    p = location / "adapter_model.safetensors"
    require(cfg["base_model_name_or_path"] == spec["base"] == evidence.BASE, "Different base checkpoints")
    require(cfg["revision"] == spec["revision"] == evidence.BASE_REVISION, "Different base revisions")
    require(cfg["peft_type"] == "LORA" and cfg["r"] == spec["settings"]["rank"], "Incorrect rank")
    require(spec["complete"] and sha256(p) == spec["adapter_sha256"], "Missing weights or digest mismatch")
    require(tensor_count(p, cfg["r"]) == spec["trainable"], "Incorrect trainable count")
    epochs = spec["epochs"]
    require(
        len(epochs) == spec["settings"]["epochs"]
        and spec["best"] == max(epochs, key=lambda k: epochs[k]["dev"]["utility"]),
        "Unexpected checkpoint selection",
    )
    expected = set(TEXT_DOMAINS if direct or windows else DOMAINS)
    require(set(spec["data"]) == expected, "Domain coverage mismatch")
    total = 0
    for d, v in spec["data"].items():
        path = (
            DATA / ("passages" if windows else "fragments" if direct else "supervision") / (d + ".jsonl.gz")
        )
        if archive:
            path = arc.path(arc.OUTPUT / "fragments", d)
            schema_row, _, _, cal, test = archive_reader.resources(d)
            require(
                cal["slope"] >= 0 and test["real"] == test["synthetic"] == schema_row["counts"]["test"],
                f"Missing or changed historical results: {d}",
            )
        require(v["supervision_sha256"] == sha256(path), f"Supervision changed: {d}")
        require(v["train_pairs"] <= schema(d)["counts"]["train"], "Incorrect training count")
        total += v["train_windows" if windows else "train_pairs"] * 2
        if windows:
            from .common import read

            partitions = {r["case"]: r["split"] for r in read(DATA / (d + ".jsonl.gz"))}
            sources = list(read(path))
            require(
                all(
                    r["split"] in ("train", "dev")
                    and r["split"] == partitions[r["case"]]
                    and r["targets"] == ["R", "M"]
                    and passages.MIN_TRAIN <= r["width"] <= passages.WIDTH
                    and set(r) == {"case", "split", "targets", "width", "variant", "starts"}
                    for r in sources
                ),
                f"Passage training gate failed: {d}",
            )
            for split in ("train", "dev"):
                selected = [r for r in sources if r["split"] == split]
                require(
                    len(selected) == v[split + "_windows"]
                    and len({r["case"] for r in selected}) == v[split + "_pairs"],
                    f"Window count changed: {d}",
                )
            cfg, tested = passages.configuration(d)
            require(
                tested["real"] == tested["synthetic"] == schema(d)["counts"]["test"]
                and len(cfg["ranks"]["human"]) == len(cfg["ranks"]["model"]) == schema(d)["groups"]["cal"],
                f"Incomplete passage evaluation: {d}",
            )
            report = load_json(passages.OUTPUT / (d + ".json"))["checks"]["test"]["evidence"]
            require(
                report["max_error"] < 1e-10
                and report["total"] == report["checked"]
                and report["n"] == 2 * tested["real"],
                f"Ledger mismatch: {d}",
            )
    print(location.name, spec["trainable"], "parameters", total, "training inputs", spec["best"], flush=True)


def verify_tables():
    from . import direct_eval, groupcheck, predictions

    index = load_json(RESULTS / "audit.json")
    require(set(index["domains"]) == set(DOMAINS) and len(CORE) == 24, "Missing domains")
    for d in DOMAINS:
        s = schema(d)
        require(sha256(DATA / (d + ".jsonl.gz")) == s["sha256"], f"Data changed: {d}")
        group = groupcheck.load(d)
        require(group["reference"] == sha256(ARTIFACTS / "reference" / (d + ".json")), "Reference changed")
        for e in ["lora", "reference"] + (["direct"] if d in TEXT_DOMAINS else []):
            if e != "reference":
                delta = ARTIFACTS / ("direct" if e == "direct" else "adapter") / "adapter_model.safetensors"
                require(sha256(delta) == group[e], "Group scores do not match weights")
            forms = group["ranks"][e]
            require(len(forms["human"]) == len(forms["model"]) == s["groups"]["cal"], "Incorrect group count")
            require(all(q == sorted(q) for q in forms.values()), "Unsorted calibration scores")
            file = ARTIFACTS / ("direct-calibration" if e == "direct" else "calibration") / (d + ".json")
            settings = load_json(file)
            require(settings["sha256"] == s["sha256"] and settings[e]["slope"] >= 0, "Unexpected calibration")
            result = RESULTS / ("direct" if e == "direct" else "domains") / (d + ".json")
            rows = [
                r
                for r in load_json(result)
                if r["split"] == "test" and r["kind"] == "main" and r["engine"] == e
            ]
            require(
                len(rows) == 1 and rows[0]["real"] == rows[0]["synthetic"] == s["counts"]["test"],
                "Test size mismatch",
            )
        if d in TEXT_DOMAINS:
            require(bool(direct_eval.replay(d)), "Missing raw scores")
        require(bool(predictions.replay(d)), "Missing evidence scores")
    print("tables", len(DOMAINS), "domains", flush=True)


def verify_distributable():
    """Recreate all published training prompts and the rendered gallery using only local data."""
    from . import explorer, export_sft, open_pairs
    from .readable import INFO
    from .readable import audit as inspect_books

    require(inspect_books() == load_json(INFO), "Public excerpts do not reproduce their measurements")
    require(open_pairs.audit() == load_json(open_pairs.INFO), "Technical texts or chart renders changed")
    export_sft.package(verify=True)
    contents = explorer.dataset()
    require(
        explorer.render(contents) == (RELEASE / "explorer.html").read_text(encoding="utf8"), "Stale explorer"
    )
    print("gallery", len(contents["gallery"]["rows"]), "held-out pairs", flush=True)


def verify_anchors():
    from . import tiny_luma
    from .common import read

    report = load_json(tiny_luma.REPORT)
    require(report["mapping_sha256"] == sha256(tiny_luma.OUTPUT), "Changed luma index")
    require(
        report["distinct_luma"] == report["archive"] == report["matched_once"] == 60000,
        "A historical CIFAR-10 image lacks a unique match",
    )
    require(report["matches"]["all_model"]["missing"] == 60000, "Model-side luma match")
    remaining = {r["case"]: r["split"] for r in read(DATA / "photo-32.jsonl.gz")}
    used = set()
    for r in read(tiny_luma.OUTPUT):
        split = remaining.pop(r["case"])
        require(len(r["anchors"]) == 1, "Missing or ambiguous luma match")
        batch, i, label = r["anchors"][0]
        require(
            (batch, i) not in used and 0 <= i < 10000 and 0 <= label < 10, "Invalid or reused CIFAR reference"
        )
        require(
            (batch == "test_batch.bin") == (split == "test") == (r["partition"] == "test"),
            "Unexpected test partition",
        )
        used.add((batch, i))
    require(not remaining and len(used) == report["matches"]["released"]["n"], "Incomplete anchor coverage")
    print("CIFAR", len(used), "unique references", flush=True)


def verify_deep():
    from . import (
        counts_alerts,
        counts_board,
        counts_check,
        field_guide,
        glossary,
        matched_view,
        replay_audit,
        replicate,
        score_shift,
        study_scope,
    )
    from .audit import audit

    study_scope.publish(verify=True)
    field_guide.publish(verify=True)
    require(glossary.FILE.read_text(encoding="utf-8") == glossary.render(), "Measurement dictionary is stale")
    for engine in score_shift.PANELS:
        score_shift.read_archive(engine)
        matched_view.pack(engine)
    counts_alerts.verify()
    ready = replicate.availability()
    replay_audit.check(complete=all(ready.values()))
    require(
        set(load_json(replay_audit.OUT)["analyses"]) == {k for k, available in ready.items() if available},
        "Recheck every available analysis in a separate offline directory",
    )

    require(audit(DOMAINS) == load_json(RESULTS / "audit.json"), "Inconsistent provenance or pairing counts")
    verify_distributable()
    training(False)
    training(True)
    training(False, windows=True)
    training(True, archive=True)
    counts_check.verify()
    counts_board.main(verify=True)
    if ready["verse-fit"] or (RELEASE / "verse.html").exists():
        from . import verse_page

        verse_page.main(verify=True)
    verify_tables()
    verify_anchors()


def main():
    parser = argparse.ArgumentParser(description="Check the offline Origin24 research distribution")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--deep", action="store_true", help="Also read matrices and validate all checkpoints")
    flags.add_argument(
        "--write", action="store_true", help="Maintainer: rebuild checksums after all checks pass"
    )
    opts = parser.parse_args()
    try:
        if not opts.write:
            verify_hashes()
        if opts.deep or opts.write:
            verify_deep()
        if opts.write:
            MANIFEST.write_text("".join(checksums()), encoding="utf-8", newline="\n")
            verify_hashes()
    except (KeyError, ValueError, OSError, TypeError) as error:
        print("Release check failed:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
