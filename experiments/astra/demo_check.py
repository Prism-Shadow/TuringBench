"""Exercise real CLI processes and an extracted portable kit. Output only local examples."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from core import (
    BASE,
    HERE,
    OUT,
    WORK,
    canon,
    hash_file,
    index,
    load,
    normalize,
    require,
    save,
    sha,
    weights,
    write,
)

EX = OUT / "examples"
RESULTS = OUT / "results"
TOPIC = "傍晚停电，老街修表铺的师傅从柜台下面摸出一只旧手电"


def command(cwd, name, cmd):
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "TB_ASTRA_BASE": str(weights(BASE)),
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, *map(str, cmd)], cwd=cwd, env=env, capture_output=True, timeout=800
    )
    write(WORK / (name + ".stderr.log"), result.stderr)
    require(
        result.returncode == 0, name + " failed\n" + result.stderr.decode("utf8", errors="replace")[-2500:]
    )
    return json.loads(result.stdout.decode("utf8"))


def verify_one(text, obj):
    text = normalize(text)
    require(obj["native_thinking"] and obj["text_sha256"] == sha(text), "wrong input or mode")
    require(0 <= obj["p_ai"] <= 1 and len(obj["evidence"]) == 3, "bad scores")
    for cue in obj["evidence"]:
        require(cue["metric"] in obj["analysis"], "summary missing metric")
        for e in cue["examples"]:
            require(e["quote"] == text[e["start"] : e["end"]], "offset or quotation mismatch")


def check_kit(device="cuda"):
    predictions = index(RESULTS / "full_test.jsonl")
    pair = load(EX / "pair.json")
    source = EX / "sample.txt"
    zipfile = OUT / "detector-kit.zip"
    scores = {}
    with TemporaryDirectory(dir=WORK) as tmp:
        tmp = Path(tmp)
        with ZipFile(zipfile) as z:
            require(
                all((tmp / filename).resolve().is_relative_to(tmp) for filename in z.namelist()), "zip path"
            )
            z.extractall(tmp)
        for line in (tmp / "SHA256SUMS").read_text("utf8").splitlines():
            digest, name = line.split("  ", 1)
            require(
                (tmp / name).resolve().is_relative_to(tmp) and hash_file(tmp / name) == digest,
                "kit file mismatch",
            )
        require((tmp / "sample.txt").read_bytes() == source.read_bytes(), "wrong portable example")
        for tag, exe, path, example in (
            ("local", HERE / "discriminator.py", source, pair["generated"]),
            ("standalone", "detect.py", "sample.txt", pair["generated"]),
            ("historical", "detect.py", EX / "historical.txt", pair["historical"]),
        ):
            args = [exe, "--file", path, "--json", "--device", device]
            if device == "cuda":
                args.append("--probe")
            res = command(tmp, tag + "-" + device, args)
            verify_one(example["text"], res)
            if device == "cuda":
                probe = res["paragraph_check"]
                require(0 < probe["tested"] == len(probe["results"]) <= 8, "missing paragraph tests")
                text = normalize(example["text"])
                for e in probe["results"]:
                    require(text[e["start"] : e["end"]].startswith(e["excerpt"]), "probe offset drift")
                    require(
                        sha(normalize(text[: e["start"]] + "\n\n" + text[e["end"] :]))
                        == e["remaining_text_sha256"],
                        "deletion mismatch",
                    )
            ref = predictions[example["id"]]
            scores[tag] = dict(
                id=example["id"],
                p_ai=res["p_ai"],
                batch_p_ai=ref["p_ai"],
                delta_vs_batch=res["p_ai"] - ref["p_ai"],
                verified=res["free_generation"]["verified"],
                summary_sha256=sha(res["analysis"]),
                response_sha256=sha(json.dumps(res, sort_keys=True)),
            )
            if tag == "local":
                save(EX / ("result.json" if device == "cuda" else "result-cpu.json"), res)
            if tag == "historical":
                save(
                    EX / ("historical-result.json" if device == "cuda" else "historical-result-cpu.json"), res
                )
            print(device, tag, scores[tag], flush=True)
    require(scores["local"] == scores["standalone"], "zip result disagrees with source CLI")
    save(
        RESULTS / ("portable_" + device + ".json"),
        dict(device=device, scores=scores, zip_sha256=hash_file(zipfile)),
    )


def check_writer():
    obj = command(
        HERE,
        "writer-demo",
        [
            HERE / "write_one.py",
            "--domain",
            "zh-essay",
            "--topic",
            TOPIC,
            "--units",
            "650",
            "--edits",
            "1",
            "--json",
        ],
    )
    records = obj["records"]
    save(EX / "writer-round.json", obj)
    require(len(records) == 2 and records[1]["feedback_used"], "missing editorial pass")
    require(
        not records[1]["quality"]["issues"] and records[1]["similarity_to_prior"] < 0.95,
        "revision too close or incomplete",
    )
    for r in records:
        require(r["model"] == obj["generated_by"] and r["text_sha256"] == sha(r["text"]), "bad receipt")
        require("review" in r, "draft could not be scored")
        verify_one(r["text"], r["review"])
        print(
            "draft",
            r["round"],
            r["units"],
            r["quality"]["issues"],
            r["review"]["p_ai"],
            r["review"]["free_generation"]["verified"],
            flush=True,
        )
    print("drafts_differ", canon(records[0]["text"]) != canon(records[1]["text"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["kit", "writer", "both"], default="both")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    opt = p.parse_args()
    if opt.part in ("kit", "both"):
        check_kit(opt.device)
    if opt.part in ("writer", "both"):
        check_writer()
