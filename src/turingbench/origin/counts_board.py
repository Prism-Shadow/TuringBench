"""Standalone browser replay for every primary paired count prediction, with no calls to a server."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

from . import counts as c
from . import counts_alerts, cue_transfer, gallery, genres, score_shift
from . import counts_infer as run
from . import counts_reader as reader
from .catalog import domain_table, load_json, matrix, sha256
from .common import RELEASE, dump, read
from .counts_app import test_info, transfer, transfer_scores
from .decision import LABELS_ZH

DEST = RELEASE / "evidence.html"
VIEW = Path(__file__).parent / "view"
FAMILIES = dict(
    behavior="行为", social="社交", visual="视觉", writing="写作", extension="扩展材料", genres="英文文类"
)


def readable():
    """Identical to the authorized text windows in the main gallery. Do not include external test rows."""
    from .text_trace import Trace

    books = {r["Text#"]: r for r in read(RELEASE / "sources" / "books.jsonl.gz")}
    notices = {f.stem: f.read_text(encoding="utf8") for f in sorted((gallery.ROOT / "notices").glob("*.txt"))}
    excerpts = {}
    matches = {d: {r["case"]: r for r in matrix(d, ["test"])} for d in gallery.DOMAINS if d != "data-viz"}
    lexical = {d: c.reference(d) for d in matches}
    for name in ("fiction", "technical"):
        for r in read(gallery.ROOT / (name + ".jsonl.gz")):
            if r["split"] != "test":
                continue
            key = r["case"]
            domain = r.get("domain", "fiction")
            fields = matches[domain][key]
            ack = gallery.credit(r, books)
            if (
                key in excerpts
                or (ack["notice"] and ack["notice"] not in notices)
                or fields["year"] != int(r["year"])
                or fields["group"] != r["group"]
                or fields["model"] != r["model"]
            ):
                raise ValueError("Invalid attribution or changed text")
            ref = lexical[domain]
            traces = []
            for i, text in enumerate([r["human"], r["ai"]]):
                obj = Trace(text)
                cells = c.clues(ref, fields["x"][i])
                checks = {}
                for row in c.leaders(cells).values():
                    j, observed, *_ = cells[row]
                    field = ref["columns"][j]
                    checks[field] = obj.inspect(field, observed)
                traces.append(checks)
            excerpts[key] = dict(**ack, text=[r["human"], r["ai"]], generator=r["model"], traces=traces)
    for d, items in matches.items():
        eligible = {r["case"]: r for r in c.matrix(d) if r["split"] == "test"}
        for k in items.keys() & excerpts.keys():
            if k not in eligible or any(
                items[k][field] != eligible[k][field] for field in ("year", "x", "group")
            ):
                raise ValueError("Historical version and original excerpt differ")
    if len(excerpts) != 607:
        raise ValueError("Missing authorized texts")
    used = {v["notice"] for v in excerpts.values()}
    return excerpts, {k: v for k, v in notices.items() if k in used}


def terms(ref):
    return {
        str(t["column"]): dict(
            cuts=t["cuts"], span=t["span"], cells=[[*row, c.rank(*row[:2])] for row in t["cells"]]
        )
        for t in ref["terms"]
    }


def single(cells, scores, index):
    """Pack the observed values and exact leave-one-line-out margins. No labels inform the selection."""
    selected = c.leaders(cells)
    if set(scores) != {"full", *selected}:
        raise ValueError("Missing saved variant")
    full = scores["full"]
    values = []
    for j, v, m, h, rank in cells:
        a = index[str(j)]
        k = bisect_right(a["cuts"], v)
        if a["cells"][k][:2] != [m, h] or a["cells"][k][-1] != rank:
            raise ValueError("Wrong matched counts")
        values.append([j, k, v, c.measured(v)])
    return [
        full["margin"],
        scores.get("model"),
        scores.get("human"),
        full["tokens"],
        full["corrections"],
        c.simple(cells),
        values,
    ]


def primary(domain, ref, index, records):
    pairs = [r for r in c.matrix(domain) if r["split"] == "test"]
    by_key = {r["case"]: r for r in pairs}
    if len(by_key) != len(pairs):
        raise ValueError("Ambiguous public pairing")
    items = {}
    for p in records:
        if p["split"] != "test" or p["tag"] not in run.DIRECT:
            continue
        key, tag = p["case"], p["tag"]
        side = run.DIRECT.index(tag)
        row = by_key[key]
        cells = c.clues(ref, row["x"][side])
        messages = {name: c.generate(domain, v) for name, v in c.variants(cells)}
        ident = dict(
            case=key, tag=tag, split="test", input=hashlib.sha256(dump(messages).encode()).hexdigest()[:32]
        )
        run.validate(p, ident, messages, p["free"] is not None)
        if (key, side) in items:
            raise ValueError("Duplicate primary observation")
        items[key, side] = single(cells, p["output"], index)
    if len(items) != 2 * len(pairs):
        raise ValueError("Missing holdout")
    return [
        [r["case"], r["year"], r["group"], r["lang"], items[r["case"], 0], items[r["case"], 1]] for r in pairs
    ]


def assemble(domain, family, ref, cal, analysis, items, note):
    spec = c.definition(domain)
    index = terms(ref)
    samples = primary(domain, ref, index, items)
    test = analysis["test"]
    if len(samples) != test["pairs"] or len({s[2] for s in samples}) != test["groups"]:
        raise ValueError("Unmatched public population")
    if not all(0 < r[1] < 2022 for r in samples):
        raise ValueError("Historical anchor is out of range")
    region = cue_transfer.book(domain)
    used = set()
    for row in samples:
        row.append(c.fold(row[2]))
        for record in row[4:6]:
            for j, k, _, _ in record[6]:
                used.add(f"{j}.{k}")
    return dict(
        replication=dict(
            labels=region["labels"],
            denominators=region["denominators"],
            comparison=region["comparison"],
            bins={k: region["bins"][k] for k in sorted(used)},
        ),
        id=domain,
        family=family,
        label=spec["label"],
        columns=ref["columns"],
        labels=[spec["description"][k] for k in ref["columns"]],
        terms=index,
        train=ref["pairs"],
        samples=samples,
        cal=cal["chinese"],
        simple={k: cal["simple"][k] for k in ("slope", "offset")},
        note=note,
        test=test_info(test),
        bands=test["bands"],
        priors=test["priors"],
    )


def attributes():
    from .catalog import IMAGES
    from .glossary import TEXT
    from .image_trace import METHODS, qualification
    from .measurement import dictionary

    excerpts, notices = readable()
    return dict(
        families=FAMILIES,
        labels=LABELS_ZH,
        reasons=reader.REASONS,
        statuses=cue_transfer.STATUS,
        replication={k: cue_transfer.explanation(k) for k in cue_transfer.STATUS},
        readings=dictionary(),
        text_methods=TEXT,
        images=sorted(IMAGES),
        metrics={k: dict(calculation=v, qualification=qualification(k)) for k, v in METHODS.items()},
        decisive=reader.DECISIVE,
        tail=reader.ALPHA,
        effect=c.MIN_CHANGE,
        empty=c.EMPTY,
        prompt=c.PROMPT,
        excerpts=excerpts,
        notices=notices,
    )


def domain_order():
    return {**{k: v["family"] for k, v in domain_table().items()}, **{d: "genres" for d in genres.LABELS}}


def enrich(panel, alerts):
    """Expose the same prior-specific, direction-specific diagnostics as the manual CLI."""
    d = panel["id"]
    panel["reversal"] = any(v["chinese"]["auc"] < 0.5 for v in transfer_scores(d).values())
    local = alerts[d]
    if local["groups"] != panel["test"]["groups"] or local["test"] != len(panel["samples"]):
        raise ValueError("Mismatched alert panel")
    panel["alerts"] = {
        str(p): {s: counts_alerts.describe(local, p / 100, s) for s in counts_alerts.method.LABELS}
        for p in counts_alerts.method.PRIORS
    }
    if d in score_shift.TEXT_DOMAINS:
        panel["shifts"] = []
        for i, b in enumerate(panel["bands"]):
            info = dict(low=i / 10, high=(i + 1) / 10, routing=score_shift.bands.KNOWN, reader="counts")
            row = score_shift.lookup("counts", d, info)
            if row is None or row["pairs"] != len(panel["samples"]):
                raise ValueError("Missing same-question comparison")
            raw = row["rows"][0]
            if raw["source"] != "ai" or (raw["human"], raw["model"]) != (
                (b["human"], b["model"]) if b else (0, 0)
            ):
                raise ValueError("Band membership changed")
            panel["shifts"].append(row)


def dataset():
    data = attributes()
    data["version"] = c.VERSION
    data["study"] = sha256(c.SUMMARY)
    data["adapter"] = load_json(c.TRAINING)["adapter_sha256"]
    data["domains"] = []
    counts_alerts.verify()
    alerts = load_json(counts_alerts.OUTPUT)["domains"]
    for d, family in domain_order().items():
        ref, bundle, analysis = reader.resources(d)
        path = c.path(d, "raw")
        out = assemble(d, family, ref, bundle["parameters"], analysis, read(path), transfer(d))
        enrich(out, alerts)
        data["domains"].append(out)
    if set(domain_order()) != set(c.NAMES):
        raise ValueError("Inconsistent domain list")
    return data


def render(data):
    """No network, analytics, dynamically evaluated code, external scripts or untrusted HTML."""
    html = (VIEW / "evidence.html").read_text(encoding="utf8")
    for name in ("css", "js"):
        html = html.replace(
            "/*__" + name.upper() + "__*/", (VIEW / ("evidence." + name)).read_text(encoding="utf8")
        )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return html.replace("/*__DATA__*/", payload)


def main(verify=False):
    doc = dataset()
    out = render(doc)
    if verify:
        if DEST.read_text(encoding="utf8") != out:
            raise ValueError("Stale 36-domain evidence replay")
    else:
        DEST.write_text(out, encoding="utf8", newline="\n")
    print(
        "count board",
        len(doc["domains"]),
        sum(len(d["samples"]) for d in doc["domains"]),
        "pairs",
        len(doc["excerpts"]),
        "readable pairs",
        DEST.stat().st_size,
        flush=True,
    )


if __name__ == "__main__":
    main()
