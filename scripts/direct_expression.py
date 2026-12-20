"""Export candidate profiles or validate real model responses; no automatic calls or edits."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import direct_expression as d
from turingbench.essay_discriminator import frozen, immutable
from turingbench.io import Invalid, read, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("request", "validate"))
    p.add_argument("mode", choices=tuple(d.SYSTEMS))
    p.add_argument("task", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--response", type=Path)
    p.add_argument("--request", type=Path, dest="saved_request")
    a = p.parse_args()
    if not any(a.output.resolve().is_relative_to(ROOT / folder) for folder in ("outputs", "private")):
        raise Invalid("Tasks and responses belong in outputs/ or private/")
    task = read(a.task)
    request = d.request(a.mode, task)
    if a.action == "validate":
        if a.response is None or a.saved_request is None:
            raise Invalid("Supply the actual response and its exported --request artifact")
        if frozen(a.saved_request) != request:
            raise Invalid("Saved request belongs to a different task or profile version")
        result = {"request_sha256": request["request_sha256"], "profile": d.VERSION,
                  "response_sha256": sha256(a.response),
                  "prediction": d.prediction(a.mode, a.response.read_text(encoding="utf-8"), task)}
    else:
        result = request
    artifact = immutable(a.output, result)
    print(json.dumps({"output": str(a.output), "sha256": artifact["sha256"], "model_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
