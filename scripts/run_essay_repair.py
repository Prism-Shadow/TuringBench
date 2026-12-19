"""A frozen nine-call repair round driven by received human judgments."""
import argparse
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
from turingbench import essay_repair as repair
from turingbench.io import Invalid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "edit", "semantic", "quality", "report"))
    p.add_argument("--root", type=Path, default=CODE_ROOT)
    p.add_argument("--executable", type=Path)
    p.add_argument("--credential-file", type=Path)
    a = p.parse_args()
    if a.action in {"prepare", "edit", "semantic"} and (not a.executable or not a.executable.is_file()):
        raise Invalid("Supply the actual installed official CLI executable")
    if a.action == "prepare":
        result = repair.prepare(a.root, a.executable)
    elif a.action == "report":
        result = repair.report(a.root)
    else:
        result = repair.run(a.root, a.action, a.executable, a.credential_file)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
