"""Anonymous page skeletons. Source text and original positions of the three pieces stay hidden."""

from __future__ import annotations

import argparse
import time
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from . import conference as corpus
from . import vision_generate as generate
from . import vision_tasks as tasks
from .catalog import RELEASE, load_json, save_json, sha256
from .common import dump, read, write

GRID = tasks.GRID
N = corpus.LAYERS
DOMAINS = ("slide-aesthetics", "poster")


def sheet(row, mode):
    """The visible inputs depend only on the fixed shapes and the movable shapes' sizes."""
    aspect = row["aspect"]
    h = round(min(564, 640 / aspect))
    w = round(h * aspect)
    bottom = max(h + 64, 420)
    img = Image.new("RGB", (w + 306, bottom), "#f2f4f6")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=16)
    draw.text((15, 10), "PAGE", fill="#15191f", font=font)
    draw.rectangle((14, 36, 14 + w, 36 + h), fill="white", outline="#394a58", width=1)

    def rectangle(box):
        x, y, a, b = box
        return (14 + round(x * w), 36 + round(y * h), 14 + round((x + a) * w), 36 + round((y + b) * h))

    for v in row["figures"]:
        draw.rectangle(rectangle(v), outline="#558176", width=2)
    for v in row["fixed"]:
        draw.rectangle(rectangle(v), fill="#737a82")
    draw.text((w + 36, 10), "LOOSE TEXT BLOCKS", fill="#15191f", font=font)
    details = []
    for j, i in enumerate(tasks.order(row["case"], N, mode)):
        x, y = w + 36, round(36 + j * (bottom - 42) / N)
        a, b = row["moving"][i][2:]
        fs = row["font"][i]
        label = "ABC"[j]
        draw.text((x, y), label, fill="#161c24", font=font)
        factor = min(1, 235 / (a * w), ((bottom - 42) / N - 33) / (b * h))
        draw.rectangle((x, y + 26, x + round(a * w * factor), y + 26 + round(b * h * factor)), fill="#2f5792")
        details.append(
            f"{label}: {100 * a:.2f}% wide, {100 * b:.2f}% tall, font {100 * fs:.2f}% of page height"
        )
    kind = "conference poster" if row["domain"] == "poster" else "presentation slide"
    prompt = (
        f"Finish the layout of this academic {kind}. Fit three text blocks on the white page. "
        "Avoid covering fixed grey text or one another. Outlines show images. "
        "Respect type hierarchy and look for natural alignments. Samples on the right may be reduced. "
        "Use their true sizes relative to this page:\n"
        + "\n".join(details)
        + "\nFor each of A, B, C choose one horizontal x and vertical y digit. "
        "0 means left or top aligned, 4 centered, 8 right or bottom aligned. "
        "Other digits from 0 to 8 are evenly spaced in the available space after subtracting the block size. "
        "Give just one pair of xy digits per line in alphabetical order, no labels, no spaces."
    )
    return img, prompt


def folder(d, archive=corpus):
    return archive.WORK / d


def view_path(d, key, mode, archive=corpus):
    return folder(d, archive) / f"{key}-{mode}.png"


def prepare(d, archive=corpus):
    folder(d, archive).mkdir(parents=True, exist_ok=True)
    samples = archive.records(d)
    for r in samples:
        for mode in (0, 1):
            img, prompt = sheet(r, mode)
            path = view_path(d, r["case"], mode, archive)
            img.save(path, compress_level=1)
            cfg = dict(domain=d, n=N, case=r["case"], mode=mode, prompt=prompt, sha256=sha256(path))
            save_json(path.with_suffix(".json"), cfg)
    print(d, len(samples) * 2, "diagrams", flush=True)


def inputs(d, archive=corpus):
    for r in archive.records(d):
        for mode in (0, 1):
            path = view_path(d, r["case"], mode, archive)
            spec = load_json(path.with_suffix(".json"))
            if (r["case"], mode, d, N, sha256(path)) != (
                spec["case"],
                spec["mode"],
                spec["domain"],
                spec["n"],
                spec["sha256"],
            ):
                raise ValueError("Stale conference request")
            yield path, spec


def answer_path(d, m, archive=corpus):
    return archive.HOME / f"{d}-{m}.jsonl.gz"


def check(r, d):
    if len(r["valid"]) != 2 * N or len(r["mass"]) != 2 * N or any(not 0 <= v <= 1.00001 for v in r["mass"]):
        raise ValueError("Diagnostic length")
    return tasks.arrange(d, r["code"], tasks.order(r["case"], N, r["mode"]))


def predict(d, m, model, processor, device, batch, archive=corpus):
    start = time.monotonic()
    pairs = {(v["case"], v["mode"]): (p, v) for p, v in inputs(d, archive)}
    scratch = archive.WORK / f"generated-{d}-{m}.jsonl"
    saved = {}
    if scratch.is_file():
        for r in read(scratch):
            k = r["case"], r["mode"]
            if k in saved or tasks.fingerprint(pairs[k][1], m) != r["request"]:
                raise ValueError("Changed conference prompt or duplicate")
            check(r, d)
            saved[k] = r
    todo = [v for k, v in pairs.items() if k not in saved]
    with scratch.open("a", encoding="utf-8", newline="\n") as f:
        for j in range(0, len(todo), batch):
            curr = todo[j : j + batch]
            prompts = []
            for image, cfg in curr:
                with Image.open(image) as pic:
                    prompts.append(generate.request(cfg, pic.convert("RGB")))
            result = generate.answer(model, processor, device, d, N, prompts)
            for (_, q), out in zip(curr, result, strict=True):
                rec = dict(case=q["case"], mode=q["mode"], request=tasks.fingerprint(q, m), **out)
                check(rec, d)
                f.write(dump(rec) + "\n")
                f.flush()
                saved[q["case"], q["mode"]] = rec
            if j % (batch * 15) == 0 or j + batch >= len(todo):
                print(d, m, len(saved), len(pairs), round(time.monotonic() - start, 1), flush=True)
    if set(saved) != set(pairs):
        raise ValueError("Missing placement")
    path = answer_path(d, m, archive)
    write(path, (saved[k] for k in sorted(saved)))
    save_json(
        path.with_suffix(".meta.json"),
        dict(
            sha256=sha256(path),
            data=sha256(archive.HOME / (d + ".jsonl.gz")),
            n=len(saved),
            snapshot=load_json(RELEASE / "sources" / "models.json")[m]["sha"],
        ),
    )


def outputs(d, m, archive=corpus):
    file = answer_path(d, m, archive)
    meta = load_json(file.with_suffix(".meta.json"))
    if (
        meta["data"] != sha256(archive.HOME / (d + ".jsonl.gz"))
        or meta["sha256"] != sha256(file)
        or meta["snapshot"] != load_json(RELEASE / "sources" / "models.json")[m]["sha"]
    ):
        raise ValueError("Incorrect publication layout cache")
    out = {}
    for r in read(file):
        k = r["case"], r["mode"]
        if k in out:
            raise ValueError("Duplicate answer")
        out[k] = dict(grid=check(r, d), mass=mean(r["mass"]), valid=mean(r["valid"]))
    expected = {(r["case"], mode) for r in archive.records(d) for mode in (0, 1)}
    if set(out) != expected or len(out) != meta["n"]:
        raise ValueError("Changed layout prompts")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", *tasks.GENERATORS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--earlier", action="store_true")
    opt = p.parse_args()
    if opt.earlier:
        from . import earlier_pages as archive
    else:
        archive = corpus
    if opt.stage == "prepare":
        for d in DOMAINS:
            prepare(d, archive)
    else:
        model, processor, _ = generate.load(opt.stage, opt.device)
        for d in DOMAINS:
            predict(d, opt.stage, model, processor, opt.device, opt.batch, archive)
