"""Train with an isolated TB_ROOT. The original supervision, weights and calibrations stay unchanged."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from . import archive_set as arc
from . import segments
from .catalog import STUDIES, load_json, save_json, schema, sha256, vector
from .common import ROOT, SEED, read, write
from .writing import features

LOCAL = arc.SCRATCH / "work"
PREPARED = arc.SCRATCH / "prepared.json"
ARGS = (
    "--direct",
    "--publish",
    "--rank",
    "16",
    "--lr",
    "0.0001",
    "--batch",
    "6",
    "--accumulate",
    "10",
    "--cap",
    "2000",
    "--dev-cap",
    "96",
    "--epochs",
    "2",
)


def signature(text):
    """For a private set membership check only. Never write a hash of an individual text."""
    norm = unicodedata.normalize("NFKC", text).casefold()
    letters = "".join(c for c in norm if c.isalnum())
    if letters:
        return hashlib.sha256(letters.encode("utf-8")).digest()
    return None


def overlaps(texts, tokenizer):
    exact = []
    head = []
    for text in texts:
        exact.append(signature(text))
        seen = "".join(segments.segment(text, tokenizer)["parts"])
        head.append(signature(seen))
    return exact, head


def private():
    from .fragments import tokenizer
    from .zh_history import TEXTS

    tok = tokenizer()
    versions = {r["case"]: r for r in read(TEXTS)}
    compared = []
    prior = [set(), set()]
    counts = Counter()
    for name in arc.SOURCES:
        target = LOCAL / (name + ".jsonl.gz")
        todo = {r["case"]: (d, r) for d in STUDIES[name] for r in arc.selected(d)}
        columns = {d: schema(d)["columns"] for d in STUDIES[name]}

        def generate():
            for r in read(Path("work") / target.name):
                case = r["case"]
                if case not in todo:
                    continue
                d, known = todo.pop(case)
                if d != r["domain"] or any(r[k] != known[k] for k in ("group", "split", "lang")):
                    raise ValueError("Private text has different identifiers")
                if d == "copywriting":
                    v = versions.pop(case)
                    if any(v[k] != r[k] for k in ("group", "split", "context")) or v["study"] != r["human"]:
                        raise ValueError("Wrong product version")
                    r["human"] = v["original"]
                values = [r["human"], r["ai"]]
                if known["x"] != [vector(columns[d], features(v)) for v in values]:
                    raise ValueError("Supplied text does not match public measurements")
                keys = overlaps(values, tok)
                if r["split"] in ("test", "external"):
                    compared.append((case, keys))
                else:
                    for seen, digests in zip(prior, keys, strict=True):
                        seen.update(x for x in digests if x)
                counts[d] += 1
                if sum(counts.values()) % 5000 == 0:
                    print("checked private pairs", sum(counts.values()), flush=True)
                yield {k: r[k] for k in ("domain", "case", "split", "group", "lang", "human", "ai")}

        write(target, generate())
        if todo:
            raise ValueError("Missing selected text")
    if len(versions) != load_json(arc.SELECTION)["removed_products"]:
        raise ValueError("Unmatched product version")

    def coincidences():
        for case, keys in sorted(compared):
            full, prefix = [[v in seen for v in values] for seen, values in zip(prior, keys, strict=True)]
            yield dict(case=case, whole=full, prefix=prefix)

    write(arc.REPEATS, coincidences())
    print("aligned", counts, "held", len(compared), flush=True)


def isolated(module, *options):
    env = dict(os.environ)
    env.update(
        TB_ROOT=str(arc.BUILD.resolve()),
        TB_MODELS=str(Path(os.getenv("TB_MODELS", "models")).resolve()),
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), env.get("PYTHONPATH", ""))).rstrip(os.pathsep),
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
    )
    if env.get("TB_STUDENT"):
        env["TB_STUDENT"] = str(Path(env["TB_STUDENT"]).resolve())
    subprocess.run(
        [sys.executable, "-u", "-m", "turingbench.origin." + module, *options],
        cwd=arc.SCRATCH,
        env=env,
        check=True,
    )


def fingerprint():
    files = {}
    for d in arc.DOMAINS:
        for p in (
            arc.path(arc.STUDY / "data", d),
            arc.path(LOCAL / "fragments", d),
            arc.STUDY / "model/reference" / (d + ".json"),
            arc.path(arc.STUDY / "data/fragments", d),
            arc.STUDY / "data/schema" / (d + ".json"),
        ):
            files[p.relative_to(arc.SCRATCH).as_posix()] = sha256(p)
    for name in arc.SOURCES:
        p = LOCAL / (name + ".jsonl.gz")
        files[p.relative_to(arc.SCRATCH).as_posix()] = sha256(p)
    return dict(
        selection=sha256(arc.SELECTION),
        overlap=sha256(arc.REPEATS),
        files=files,
        domains=sha256(ROOT / "01_domains/domains.csv"),
    )


def prepare():
    arc.summarize(stage=True)
    domains = Path("01_domains/domains.csv")
    target = arc.BUILD / domains
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(ROOT / domains, target)
    private()
    isolated("fit", *arc.DOMAINS)
    isolated("fragments", "--workers", "1")
    for d in arc.DOMAINS:
        for source, dest in (
            (arc.path(arc.STUDY / "data/fragments", d), arc.path(arc.OUTPUT / "fragments", d)),
            (arc.STUDY / "model/reference" / (d + ".json"), arc.MODEL / "reference" / (d + ".json")),
        ):
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dest)
    save_json(PREPARED, fingerprint())


def train():
    if (
        load_json(PREPARED) != fingerprint()
        or sha256(arc.SELECTION) != sha256(arc.SCRATCH / "selection.json")
        or sha256(ROOT / "01_domains/domains.csv") != sha256(arc.BUILD / "01_domains/domains.csv")
    ):
        raise ValueError("Historical training inputs have changed")
    isolated("finetune", *ARGS)
    src = arc.STUDY / "model"
    h = load_json(src / "training-direct.json")
    if (
        h["version"] != segments.VERSION
        or not h["complete"]
        or h["seed"] != SEED
        or sorted(h["data"]) != list(arc.DOMAINS)
        or sha256(src / "direct/adapter_model.safetensors") != h["adapter_sha256"]
        or any(
            h["data"][d]["supervision_sha256"] != sha256(arc.path(arc.OUTPUT / "fragments", d))
            for d in arc.DOMAINS
        )
    ):
        raise ValueError("Incomplete or stale adapter")
    arc.ADAPTER.mkdir(exist_ok=True, parents=True)
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(src / "direct" / file, arc.ADAPTER / file)
    h.update(experiment=arc.VERSION, selection=sha256(arc.SELECTION), overlap=sha256(arc.REPEATS))
    save_json(arc.MODEL / "training.json", h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("prepare", "train"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    {"prepare": prepare, "train": train}[p.parse_args().step]()
