"""Verify that user-facing input decoders reproduce the actual released measurements."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from .catalog import RESULTS, matrix, save_json, schema, vector
from .classify import file_observation, text_observation
from .common import read
from .writing import TEXT_DOMAINS

SUPPORTED = (
    "workflows",
    "games",
    "navigation",
    "turntaking",
    "chart",
    "design",
    "ui",
    "code",
    "text",
    "qa",
    "abstracts",
)


def test_study(study):
    tables = {}
    checked = Counter()
    for row in read(f"work/{study}.jsonl.gz"):
        if row["split"] not in ("test", "external"):
            continue
        d = row["domain"]
        if d not in tables:
            tables[d] = (schema(d)["columns"], {r["case"]: r["x"] for r in matrix(d, ("test", "external"))})
        columns, pairs = tables[d]
        expected = pairs.pop(row["case"])
        for i, side in enumerate(("human", "ai")):
            if study in ("design", "ui", "chart"):
                actual, measurements, _, _ = file_observation(row[side], d)
            elif d in TEXT_DOMAINS or d == "python":
                actual, measurements, _, _ = text_observation(row[side], d)
            else:
                actual, measurements, _, _ = text_observation(json.dumps(row[side]))
            if actual != d or vector(columns, measurements) != expected[i]:
                raise ValueError(f"Inference differs from release: {d} {row['case']} {side}")
            checked[d] += 1
    if not checked or any(mapping for _, mapping in tables.values()):
        raise ValueError("Missing held-out inputs")
    print(study, dict(checked), flush=True)
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("studies", nargs="*")
    a = p.parse_args()
    import cv2

    cv2.setNumThreads(1)
    result = Counter()
    for s in a.studies or SUPPORTED:
        if s not in SUPPORTED:
            p.error("Unknown or unsupported collection")
        result.update(test_study(s))
    if not a.studies:
        save_json(RESULTS / "roundtrip.json", dict(domains=dict(result), items=sum(result.values())))
