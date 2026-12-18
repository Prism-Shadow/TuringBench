"""How often do anonymous visual choices agree with 2014 readers, after reversing the order?"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

from PIL import Image

from . import blind, preferences
from . import poster_archive as source
from . import poster_preference as ab
from . import poster_votes as data
from .catalog import save_json, sha256
from .common import dump, read, uid, write
from .inventory import MODEL_NAMES

PROFESSIONAL = (
    "The first image is an original graphic design. The second image is A and the third is B. "
    "A and B are two adaptations to a new page shape. Which of A and B looks more aesthetically "
    "pleasing while staying true to the style of the original?"
)
REVISED = (
    "First image is A, second is B. Which graphic design do you prefer on visual grounds? "
    "Consider aesthetics and the visual organization of the page."
)
WORK = Path("work/poster-preference")
DEST = data.OUT / "judges.json"


def prompt(professional):
    content = [{"type": "text", "text": (PROFESSIONAL if professional else REVISED) + "\n"}]
    content.extend({"type": "image"} for _ in range(3 if professional else 2))
    content.append({"type": "text", "text": blind.END})
    return [{"role": "system", "content": blind.SYSTEM}, {"role": "user", "content": content}]


def queries(paths, digests, identical=False):
    images = []
    if len(digests) not in (2, 3) or len(digests) != len(paths):
        raise ValueError("Mismatched visual inputs")
    for f, digest in zip(paths, digests, strict=True):
        with Image.open(f) as image:
            rgb = image.convert("RGB")
            if hashlib.sha256(rgb.tobytes()).hexdigest()[:32] != digest:
                raise ValueError("Wrong design")
            rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            images.append(rgb)
    if identical:
        images[1] = images[0]
    text = prompt(len(paths) == 3)
    return [(text, images[2:] + items) for items in (images[:2], images[1::-1])]


def key(r, same, name):
    digest = uid("poster-ab", MODEL_NAMES[name], prompt(r["panel"] == "designer"), r["images"], same)
    return dict(case=r["case"], identical=same, input=digest)


def tasks(rows):
    for k in data.PANEL_SIZES:
        panel = [r for r in rows if r["panel"] == k]
        for r in panel:
            yield r, False
        for r in sorted(panel, key=lambda r: uid("poster-same", r["case"]))[:24]:
            yield r, True


def check(record, target):
    if set(record) != set(target) | {"first", "second"} or any(record[k] != v for k, v in target.items()):
        raise ValueError("Inconsistent visual choice prompt")
    for q in (record["first"], record["second"]):
        if (
            len(q["p"]) != 3
            or type(q["format"]) is not bool
            or any(not math.isfinite(x) or not 0 <= x <= 1.00001 for x in [*q["p"], q["mass"]])
            or abs(sum(q["p"]) - 1) > 1e-5
        ):
            raise ValueError("Invalid vote")


def run(name, device):
    work = WORK / (name + ".jsonl")
    work.parent.mkdir(exist_ok=True, parents=True)
    rows = data.checked()
    paths = {r["case"]: files for r, files, _ in source.rows()}
    todo = list(tasks(rows))
    if len(paths) != len(rows):
        raise ValueError("Missing private images")
    done = list(read(work)) if work.exists() else []
    for v, (r, same) in zip(done, todo[: len(done)], strict=True):
        check(v, key(r, same, name))
    t = time.monotonic()
    if len(done) < len(todo):
        model, processor, ids = blind.load(name, device)
        for j, (r, same) in enumerate(todo[len(done) :], len(done) + 1):
            request = queries(paths[r["case"]], r["images"], same)
            first, second = blind.votes(model, processor, ids, device, request, True)
            meta = key(r, same, name)
            result = dict(**meta, first=first, second=second)
            check(result, meta)
            with work.open("a", encoding="utf8") as f:
                f.write(dump(result) + "\n")
            if j % 30 == 0 or j == 1 or j == len(todo):
                print(name, j, len(todo), round(time.monotonic() - t, 1), flush=True)
    write(data.OUT / (name + ".jsonl.gz"), read(work))


def responses(rows, name):
    log = list(read(data.OUT / (name + ".jsonl.gz")))
    choices = {}
    controls = {}
    for r, (row, same) in zip(log, tasks(rows), strict=True):
        check(r, key(row, same, name))
        choice = preferences.ballot(r)
        a, b = [max(range(3), key=r[k]["p"].__getitem__) for k in ("first", "second")]
        choice.update(always_a=a == b == 0, always_b=a == b == 1)
        (controls if same else choices)[row["case"]] = choice
    return choices, controls


def overview(subset, choices):
    c = [choices[r["case"]] for r in subset]
    if not c:
        raise ValueError("Missing visual judgments")
    return dict(
        **preferences.describe(c),
        always_a=sum(q["always_a"] for q in c),
        always_b=sum(q["always_b"] for q in c),
    )


def study(subset, choices):
    def selected(r):
        i = choices[r["case"]]["stable"]
        return i if i in (0, 1) else None

    def vote(r):
        return ab.approval(r, selected(r))

    def majority(r):
        if selected(r) is None or ab.rate(r) == 0.5:
            return None
        return vote(r) > 0.5

    return dict(
        **overview(subset, choices),
        agreement=ab.summarize(subset, vote),
        agreement_given_decision=ab.summarize(subset, lambda r: vote(r) if selected(r) is not None else None),
        majority_given_decision=ab.summarize(subset, majority),
        difference_from_human=ab.summarize(subset, lambda r: vote(r) - (1 - ab.rate(r))),
        difference_from_automatic=ab.summarize(subset, lambda r: vote(r) - ab.rate(r)),
        strict_only=ab.summarize(subset, lambda r: vote(r) if choices[r["case"]]["strict"] else 0.5),
    )


def summary():
    rows = data.checked()
    studies = {}
    for name in data.JUDGES:
        choices, controls = responses(rows, name)
        groups = ab.panels(rows)
        profiles = {k: study(subset, choices) for k, subset in groups.items()}
        by_panel = {
            k: overview([r for r in groups[k] if r["case"] in controls], controls) for k in data.PANEL_SIZES
        }
        studies[name] = dict(
            model=MODEL_NAMES[name],
            ballots=sha256(data.OUT / (name + ".jsonl.gz")),
            panels=profiles,
            controls=by_panel,
        )
        for k, v in profiles.items():
            print(name, k, v["n"], v["ai"], v["human"], v["agreement"]["mean"], v["position"], flush=True)
    save_json(DEST, dict(data=sha256(data.DATASET), studies=studies))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=(*data.JUDGES, "summary"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.step == "summary":
        summary()
    else:
        run(args.step, args.device)
