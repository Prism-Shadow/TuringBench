"""Check the public scorer with tiny, independently labelled kits."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "datasets/score.py"))["score"]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_kit(root, track="text", *, item=None, label=None):
    (root / "private").mkdir()
    inputs, labels, predictions = [], [], []
    files = ["inputs.jsonl", "private/key.jsonl"]
    for i, p in enumerate([0.1, 0.2, 0.8, 0.9, 0.5, 0.5], 1):
        d = "fiction" if i <= 4 else "technical-blog"
        if track == "charts":
            name = f"images/{i}.png"
            (root / "images").mkdir(exist_ok=True)
            (root / name).write_bytes(b"test")
            files.append(name)
            data = {"image": name}
        elif track == "text":
            data = {"text": f"sample {i}"}
        else:
            data = {"values": [i, 1.5]}
        inputs.append(dict(domain=d, **data))
        labels.append({"line": i, "case": str((i + 1) // 2), "domain": d, "y": (i - 1) % 2})
        predictions.append({"line": i, "score": p})
    inputs[0].update(item or {})
    labels[0].update(label or {})
    write_rows(root / files[0], inputs)
    write_rows(root / files[1], labels)
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    manifest = {"track": track, "domain": "all", "split": "test", "pairs": 3, "sha256": hashes}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    path = root / "predictions.jsonl"
    write_rows(path, predictions)
    return path


@pytest.mark.parametrize("track", ["text", "features", "genres", "charts"])
def test_ties_paired_vs_auc_and_equal_domain_weights(tmp_path, track):
    path = make_kit(tmp_path, track)
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[0] = {"line": 1, "result": {"domain": "fiction", "probability": 0.1}}
    write_rows(path, reversed(rows))
    result = score(tmp_path, path)
    # Both fiction pairs are ranked correctly but only three of four cross-products are.
    assert result["domains"]["fiction"] == pytest.approx(
        {"pairs": 2, "auc": 0.75, "paired": 1, "brier": 0.325}
    )
    assert result["domains"]["technical-blog"] == {"pairs": 1, "auc": 0.5, "paired": 0.5, "brier": 0.25}
    assert result["macro"] == pytest.approx({"pairs": 3, "auc": 0.625, "paired": 0.75, "brier": 0.2875})


@pytest.mark.parametrize("name", ["inputs.jsonl", "private/key.jsonl", "images/1.png"])
def test_detects_tampering(tmp_path, name):
    path = make_kit(tmp_path, "charts")
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        score(tmp_path, path)


@pytest.mark.parametrize(
    "first",
    [
        "",  # missing prediction
        '{"line":2,"score":0.3}',  # duplicate line
        '{"line":0,"score":0}',
        '{"line":true,"score":0}',
        '{"line":1,"score":true}',
        '{"line":1,"score":1.1}',
        '{"line":1,"score":NaN}',
        '{"line":1,"score":0,"score":1}',
        '{"line":1,"score":0,"result":{"probability":1}}',
        '{"line":1,"result":{"probability":0,"domain":"other"}}',
        '{"line":1,"score":0,"error":"timeout"}',
    ],
)
def test_invalid_predictions(tmp_path, first):
    path = make_kit(tmp_path)
    rest = path.read_text().split("\n", 1)[1]
    path.write_text((first + "\n" if first else "") + rest, encoding="utf-8")
    with pytest.raises(ValueError):
        score(tmp_path, path)


@pytest.mark.parametrize(
    "params",
    [
        {"item": {"case": "leaked"}},
        {"label": {"y": 1}},  # repeated side
        {"label": {"case": "unpaired"}},
        {"label": {"domain": "other"}},
        {"track": "genres", "item": {"values": [1]}},
        {"track": "features", "item": {"values": [1, None]}},
        {"track": "charts", "item": {"image": "private/key.jsonl"}},
        {"track": "charts", "item": {"image": "images/unlisted.png"}},
    ],
)
def test_invalid_kit_even_with_matching_hashes(tmp_path, params):
    path = make_kit(tmp_path, **params)
    with pytest.raises(ValueError):
        score(tmp_path, path)
