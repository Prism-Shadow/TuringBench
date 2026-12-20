"""All redistributable held-out pairs. Use frozen predictions, never score each side against its mate."""

from __future__ import annotations

import base64
from collections import Counter
from urllib.parse import urlsplit

from . import (
    archive_inputs,
    archive_reader,
    archive_set,
    classify,
    direct,
    direct_eval,
    passage_inputs,
    passages,
    predictions,
    segments,
)
from .catalog import DATA, load_json, matrix, sha256
from .common import RELEASE, read, uid
from .decision import DISQUALIFIERS, LABELS_ZH, decide
from .evidence import VERSION, calibrated

ROOT = DATA / "readable"
SIDES = ("human", "ai")
MODELS = {
    "q4": "Qwen3-4B-Instruct-2507",
    "q25": "Qwen2.5-1.5B-Instruct",
    "q4-chart": "Qwen3-4B-Instruct-2507",
}
DOMAINS = ("fiction", "architecture", "technical-blog", "data-viz")


def text_result(d, x, output, value, *, historical=False):
    """No tokenizer required for gallery passages. Reject any truncated detector input."""
    if output["clipped"]:
        raise ValueError("Cannot reconstruct a clipped input without a tokenizer")
    prob = {"parts": segments.partition(segments.normalize(value)), "clipped": False}
    if len(prob["parts"]) != output["parts"] or len(output["removed"]) != (
        output["parts"] if output["parts"] > 1 else 0
    ):
        raise ValueError("Unmatched text fragments")
    if historical:
        s, ref, settings, cal, _ = archive_reader.resources(d)
    else:
        s, ref, settings, _ = classify.artifacts(d)
        cal = direct.artifacts(d)[0]["direct"]
    z = output["margin"]
    ev, details, audit = direct.verified_reasons(prob, output["codes"], z, output["removed"], cal, 0.5)
    p = calibrated(z, cal)
    lang = classify.observed_language(value)
    if lang != output["lang"]:
        raise ValueError("Unmatched script")
    flags = classify.input_flags(x, s, ref, settings, lang=lang)
    decision, reasons = decide(cal, p, p, flags + segments.support_flags(audit, p))
    result = dict(
        probability=p, conclusion=LABELS_ZH[decision], flags=[DISQUALIFIERS[k] for k in reasons], evidence=ev
    )
    comparison = dict(
        p=p,
        decision=decision,
        proposed=output["codes"],
        model="".join(item["fragment"] for item in ev["for_model"]),
        human="".join(item["fragment"] for item in ev["against_model"]),
        # The study compares raw margins, not rounded calibrated probability changes.
        delta=[item["effect"] for item in details],
        without=[item["without"] for item in details],
    )
    return result, comparison


def same_segments(text, original, refit):
    """Each click is one stored prediction. The user cannot add up independent deletions."""
    if segments.normalize(text) != text:
        raise ValueError("An original text needs an offset map")
    sizes = [len(p) for p in segments.partition(text)]
    if len(sizes) < 2 or sum(sizes) != len(text):
        raise ValueError("This example does not support omission checks")
    for result in (original, refit):
        if len(sizes) != len(result["delta"]) or len(sizes) != len(result["without"]):
            raise ValueError("Inconsistent display order")
        if result["decision"] != "uncertain" and not result[result["decision"]]:
            raise ValueError("Missing verified reason")
    agree = original["decision"] == refit["decision"] != "uncertain"
    first = original[original["decision"]][0] == refit[refit["decision"]][0] if agree else None
    opposite = [
        i
        for i, (a, b) in enumerate(zip(original["delta"], refit["delta"], strict=True))
        if a * b < 0 and min(abs(a), abs(b)) >= segments.MIN_CHANGE
    ]
    return dict(lengths=sizes, direct=original, archive=refit, first=first, flipped=opposite)


def passage_result(d, msg, v, cal):
    """Use Python code-point offsets and the exact independent margin for each displayed piece."""
    pieces = passages.windows(passages.units(msg))
    if (
        not pieces
        or v["domain"] != d
        or classify.observed_language(msg) != v["script"]
        or [t["units"] for t in pieces] != [n for n, _ in v["parts"]]
        or sum(n for n, _ in v["parts"]) != v["units"]
    ):
        raise ValueError("Mismatched public excerpt")
    vote = passages.vote(v["parts"], cal, script=v["script"])
    result = passages.ledger(v["parts"], cal, 0.5)
    return dict(
        probability=vote["probability"],
        conclusion=vote["conclusion"],
        flags=vote["flags"],
        bias=result["intercept"],
        parts=[
            dict(start=w["start"], end=w["end"], n=w["units"], margin=e["margin"], effect=e["effect"])
            for w, e in zip(pieces, result["items"], strict=True)
        ],
    )


def credit(row, books):
    if "book" in row:
        book = books[row["book"]]
        if int(book["Issued"][:4]) != int(row["year"]):
            raise ValueError("Wrong publication date")
        info = dict(
            credit=book["Authors"],
            title="Project Gutenberg #" + row["book"],
            url="https://www.gutenberg.org/ebooks/" + row["book"],
            license="美国公版选段 · 在其他地区使用前请核对当地权利状态",
            notice=None,
        )
    else:
        info = {k: row[k] for k in ("credit", "title", "url", "license")}
        notice = "vl" if "images" in row else row["source"].split(".")[0]
        info["notice"] = notice if notice != "peps" else None
    u = urlsplit(info["url"])
    if u.scheme != "https" or u.netloc not in ("www.gutenberg.org", "github.com"):
        raise ValueError("Unexpected external link")
    return info


def build():
    books = {r["Text#"]: r for r in read(RELEASE / "sources" / "books.jsonl.gz")}
    assets = {}
    rows = []
    notices = {f.stem: f.read_text(encoding="utf-8") for f in sorted((ROOT / "notices").glob("*.txt"))}
    collections = {}
    for file in ("fiction.jsonl.gz", "technical.jsonl.gz", "charts.jsonl"):
        for row in read(ROOT / file):
            if row["split"] == ("external" if "images" in row else "test"):
                collections.setdefault(row.get("domain", "fiction"), []).append(row)
    if set(collections) != set(DOMAINS):
        raise ValueError("Unexpected gallery domains")
    for d in DOMAINS:
        chart = d == "data-viz"
        index = {r["case"]: r for r in matrix(d, ["external" if chart else "test"])}
        cache = predictions.replay(d) if chart else direct_eval.replay(d)
        if not chart:
            historical = archive_inputs.outputs(d)
            eligible = {r["case"]: r for r in archive_set.selected(d) if r["split"] == "test"}
            by_case = {v["case"]: v for v in passage_inputs.recorded(d) if v["split"] == "test"}
            cal = load_json(passages.CAL / (d + ".json"))
        det = classify.Detector("lora")
        for row in collections[d]:
            key = row["case"]
            source = index[key]
            if source["group"] != row["group"] or source["model"] != row["model"] or int(row["year"]) >= 2022:
                raise ValueError("Mismatched release")
            info = credit(row, books)
            if info["notice"] and info["notice"] not in notices:
                raise ValueError("Missing attribution")
            order = int(uid("readable-order", key), 16) % 2
            items = []
            for i, name in enumerate(SIDES):
                x = source["x"][i]
                if chart:
                    record = cache[uid(VERSION, d, x)]
                    pred = det.report(d, x, record["codes"], record["margin"])
                    summary = {k: pred[k] for k in ("probability", "conclusion", "flags", "evidence")}
                    img = row["images"][name]
                    h = img["sha256"]
                    file = ROOT / "charts" / f"{key}-{name}.png"
                    if sha256(file) != h:
                        raise ValueError("Mismatched gallery image")
                    if h not in assets:
                        assets[h] = base64.b64encode(file.read_bytes()).decode("ascii")
                    items.append(dict(image=h, style=img["style"], result=summary))
                else:
                    msg = row[name]
                    if eligible[key]["x"][i] != x or eligible[key]["group"] != row["group"]:
                        raise ValueError("Dropped or changed archive example")
                    summary, old = text_result(d, x, cache[key]["x"][i], msg)
                    _, new = text_result(d, x, historical[key, name], msg, historical=True)
                    contrast = same_segments(msg, old, new)
                    entry = by_case[key]
                    if entry["group"] != row["group"]:
                        raise ValueError("Changed ledger group")
                    ledger = passage_result(d, msg, entry["views"]["native"][name], cal)
                    items.append(dict(text=msg, result=summary, ledger=ledger, comparison=contrast))
            same = chart and items[0]["image"] == items[1]["image"]
            rows.append(
                dict(
                    case=key,
                    domain=d,
                    lang=row.get("lang"),
                    context=row.get("context"),
                    year=row["year"],
                    prompt=row["prompt"],
                    model=MODELS[row["model"]],
                    clipped=row.get("clipped", False),
                    identical=same,
                    modelSide=1 - order,
                    items=items[::-1] if order else items,
                    **info,
                )
            )
    if len(set(r["case"] for r in rows)) != len(rows):
        raise ValueError("Duplicated public example")
    rows.sort(key=lambda r: uid("readable-sequence", r["case"]))
    return dict(rows=rows, images=assets, notices=notices, counts=dict(Counter(r["domain"] for r in rows)))
