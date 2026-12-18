"""Create an offline reading room for historical and generated 4-by-7 poems."""

from __future__ import annotations

import json
from pathlib import Path

from . import verse_archive as a
from . import verse_features as f
from . import verse_study as s
from .catalog import load_json, sha256
from .common import RELEASE

VIEW = Path(__file__).parent / "view"
DEST = RELEASE / "verse.html"


def build():
    results = load_json(s.OUT / "results.json")
    data = load_json(s.OUT / "reader.json")
    test = load_json(s.OUT / "test.json")
    rows, letters, _ = s.source()
    s.answers(rows)
    if (
        any(
            x["answers"] != sha256(a.ANSWERS)
            or x["history"] != sha256(a.HISTORY)
            or x["table"] != sha256(a.TABLE)
            for x in [data, results]
        )
        or list(f.LABELS) != data["columns"]
        or list(s.MODELS) != data["deploy"]["systems"]
    ):
        raise ValueError("Changed poem source or input definitions")
    mapping = {}
    records = []
    seen = set()
    hints = 0
    for r in rows:
        candidates = {}
        for u, v in zip("".join(r["original"]), "".join(r["lines"]), strict=True):
            if u != v and mapping.setdefault(u, v) != v:
                raise ValueError("Inconsistent historical normalization")
        for mode in a.modes(r):
            for model in s.MODELS:
                name = model if mode == "plain" else model + "/hint"
                resp = s.poem(r, name)
                candidates[name] = resp["lines"] if resp["strict"] else None
        if r["split"] == "test" and all(candidates[m] for m in s.MODELS):
            seen.add(r["case"])
            pred = test["predictions"][r["case"]]
            valid = bool(r["target"]) and all(candidates.values())
            hints += int(valid)
            expected = {"historical", *s.MODELS}
            if valid:
                expected.update(k + "/hint" for k in s.MODELS)
            if set(pred) != expected:
                raise ValueError("Wrong holdout versions")
            for k, v in pred.items():
                x = f.predict(data["deploy"], [r["lines"][0], *s.poem(r, k)["lines"]], letters)
                if v != {name: x[name] for name in ("raw", "probability", "direction")}:
                    raise ValueError("Reader no longer reproduces the target scores")
        records.append(
            dict(
                case=r["case"],
                split=r["split"],
                title=r["title"],
                author=r["author"],
                file=r["file"],
                entry=r["entry"],
                index=r["index"],
                lines=r["lines"],
                text=r["original"],
                target=r["target"],
                options=r["options"],
                answers=candidates,
            )
        )
    if (
        seen != set(test["predictions"])
        or len(seen) != test["test"]["pairs"]
        or hints != test["named"]["pairs"]
    ):
        raise ValueError("Mismatched scored test keys")
    return dict(
        rows=records,
        characters=mapping,
        letters=letters,
        reader=data["deploy"],
        features=data["columns"],
        results=results["panels"],
        test=test["test"],
        named=test["named"],
        study=test["standard"],
        transfer=test["transfer"],
        version=a.ORIGIN,
        license=(a.DIR / "LICENSE.txt").read_text(encoding="utf-8"),
        answers=sha256(a.ANSWERS),
    )


def render(payload):
    text = (VIEW / "verse.html").read_text(encoding="utf-8")
    for k in ["css", "js"]:
        text = text.replace("/*__" + k.upper() + "__*/", (VIEW / ("verse." + k)).read_text(encoding="utf-8"))
    value = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return text.replace("/*__DATA__*/", value)


def main(verify=False):
    output = render(build())
    if verify:
        if DEST.read_text(encoding="utf-8") != output:
            raise ValueError("Stale poetry reading room")
    else:
        DEST.write_text(output, encoding="utf-8", newline="\n")
    print("Reading room", DEST.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
