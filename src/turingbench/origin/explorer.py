"""Build a standalone local research viewer, with no CDN or tracking dependencies."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from . import classify, field_guide, gallery, study_scope
from .__main__ import replay_observation
from .brief import attach
from .catalog import DATA, RESULTS, domain_table, load_json, schema, sha256
from .common import RELEASE, read, uid
from .decision import DISQUALIFIERS
from .evidence import VERSION
from .predictions import replay
from .writing import TEXT_DOMAINS

VIEW = Path(__file__).with_name("view")
FOCUS = (
    "domain",
    "engine",
    "kind",
    "name",
    "split",
    "real",
    "synthetic",
    "groups",
    "auc",
    "brier",
    "ece",
    "coverage",
    "issued_fpr",
    "issued_tpr",
    "fpr",
    "tpr",
    "fpr50",
    "tpr50",
    "selective_error",
    "mean_human",
    "mean_model",
    "evidence_exact",
    "evidence_recall",
    "calibration_curve",
    "interval",
)


def read_checks(path):
    out = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            record = {
                k: (float(row[k]) if row[k] else None)
                for k in ("human", "ai", "diff", "lower", "upper", "p", "q", "groups", "n")
            }
            out[row["domain"]].append(dict(record, measure=row["measure"], key=row["key"]))
    return out


def snapshot(d, engine):
    records = replay(d) if engine == "lora" else None
    det = classify.Detector(engine)
    keep = []
    for side in range(2):
        obj = replay_observation(d, 0, side)
        if records is None:
            result = det.predict(obj)
        else:
            stats = [obj[1][k] for k in schema(d)["columns"]]
            item = records[uid(VERSION, d, stats)]
            result = det.report(d, stats, item["codes"], item["margin"], script=obj[1].script)
            from .influence import annotate, saved

            s, _, settings, _ = classify.artifacts(d)
            annotate(result, saved(d, stats), settings["lora"], s)
            from .typicality import attach as compare_distances

            result = compare_distances(result, obj[1])
        result["replayed"] = True
        keep.append(attach(result))
    if int(uid("viewer-side", d), 16) % 2:
        return list(reversed(keep)), [1, 0]
    return keep, [0, 1]


def alert_panel():
    """Embed group-sampled summaries, leaving all prompt-level records in the archive."""
    path = RESULTS / "text-transfer" / "alerts.json"
    if not path.exists():
        return {}
    rows = load_json(path)
    return {
        key: dict(
            domain=row["domain"],
            common=row["common"],
            groups=row["groups"],
            excluded=row["excluded"],
            scenarios=row["one"]["scenarios"],
        )
        for key, row in rows.items()
    }


def edits_panel():
    """Retain only what the revision plot displays, especially the actual denominators."""
    path = RESULTS / "public-audit" / "edits.json"
    if not path.exists():
        return []
    points = []
    for row in load_json(path)["trajectory"]:
        points.append(
            {
                **{k: row[k] for k in ("cohort", "model", "n", "groups", "step", "operation")},
                **{k: row["means"][k] for k in ("probability", "ratio", "uncertain", "review_alert")},
                "interval": row["interval"]["probability"],
                "counts": {
                    k: row["counts"][k]
                    for k in ("up", "fall_if_up", "review_alert", "uncertain", "truncation")
                },
            }
        )
    return points


def cinema_panel():
    """Only study codes, fixed per-fold transition parameters and population summaries."""
    location = RESULTS / "cinema"
    base = DATA / "cinema"
    if not (location / "transitions.json").exists():
        return {}
    panels = load_json(location / "summary.json")["panels"]
    estimates = load_json(location / "transitions.json")
    source = load_json(base / "inputs.json")["counts"]
    screen = {}
    for tag, panel in panels.items():
        path = base / (tag + ".jsonl.gz")
        if sha256(path) != source[tag]["sha256"]:
            raise ValueError("Changed cinema examples")
        rows = [[r["film"], r["year"], r["fold"], "".join(r["blocks"])] for r in read(path)]
        if any(fold not in estimates[tag] or len(seq) % 8 for _, _, fold, seq in rows):
            raise ValueError("Missing model or invalid series")
        field = "jump" if tag == "duration" else "abab"
        screen[tag] = dict(
            rows=rows,
            models=estimates[tag],
            n=panel["all"]["blocks"],
            reference={k: vals[field] for k, vals in panel["all"]["outcomes"].items()},
        )
    return screen


def dataset():
    from . import layout_gallery, matched_view

    evaluation = RESULTS
    scope = study_scope.read_scope()
    checks = read_checks(RESULTS / "outcomes.csv")
    audit = load_json(RESULTS / "audit.json")
    engine = "lora"
    macro = load_json(evaluation / "macro.json")
    automatic = load_json(RESULTS / "automatic.json")
    judges = load_json(RESULTS / "preferences.json")
    domains = []
    for d, info in domain_table().items():
        s, _, cfg, _ = classify.artifacts(d)
        metrics = load_json(evaluation / "domains" / f"{d}.json")
        retained = [
            {k: v for k, v in r.items() if k in FOCUS}
            for r in metrics
            if r["kind"] == "main" or r["engine"] == engine and r["kind"] not in ("source",)
        ]
        detail = audit["domains"][d]
        examples, truth = snapshot(d, engine)
        domains.append(
            dict(
                id=d,
                **info,
                pairs=detail["pairs"],
                groups=s["groups"],
                counts=s["counts"],
                years=[detail["min_year"], detail["max_year"]],
                languages=detail["languages"],
                scores=retained,
                checks=checks[d],
                scope=scope.get(d),
                guide=field_guide.guide().get(d),
                limits=examples[0]["limits"],
                blockers=[DISQUALIFIERS[k] for k in cfg[engine]["blockers"]],
                examples=examples,
                truth=truth,
                automatic=next(
                    (
                        r
                        for r in automatic
                        if r["engine"] == engine and r["domain"] == d and r["split"] == "test"
                    ),
                    None,
                ),
                judges=next((r for r in judges if r["domain"] == d), None),
            )
        )
    return dict(
        domains=domains,
        alerts=alert_panel(),
        matched=matched_view.gallery(),
        edits=edits_panel(),
        cinema=cinema_panel(),
        engine=engine,
        gallery=layout_gallery.extend(gallery.build()),
        direct_domains=sorted(TEXT_DOMAINS),
        macro=macro["results"],
        draws=macro["draws"],
        counts={k: v for k, v in audit.items() if k != "domains"},
        ratings=load_json(RESULTS / "human-ratings.json")["tests"],
        saves=load_json(RESULTS / "save-behavior.json")["missed_save"],
        grid=load_json(RESULTS / "grid-outcomes.json")["test"],
    )


def render(doc):
    page = (VIEW / "page.html").read_text(encoding="utf-8")
    data = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return (
        page.replace("/*__CSS__*/", (VIEW / "style.css").read_text(encoding="utf-8"))
        .replace("/*__SCRIPT__*/", (VIEW / "app.js").read_text(encoding="utf-8"))
        .replace("/*__GALLERY__*/", (VIEW / "gallery.js").read_text(encoding="utf-8"))
        .replace("/*__LAYOUT__*/", (VIEW / "layout.js").read_text(encoding="utf-8"))
        .replace("/*__ALERTS__*/", (VIEW / "alerts.js").read_text(encoding="utf-8"))
        .replace("/*__MATCHED__*/", (VIEW / "matched.js").read_text(encoding="utf-8"))
        .replace("/*__EDITS__*/", (VIEW / "edits.js").read_text(encoding="utf-8"))
        .replace("/*__CINEMA__*/", (VIEW / "cinema.js").read_text(encoding="utf-8"))
        .replace("/*__DATA__*/", data)
    )


if __name__ == "__main__":
    path = RELEASE / "explorer.html"
    path.write_text(render(dataset()), encoding="utf-8", newline="\n")
    print(path, path.stat().st_size)
