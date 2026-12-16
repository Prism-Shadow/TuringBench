"""Prepare, run and replay versioned content/rewriting audits."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import audit_api, audit_batch
from turingbench.io import Invalid, read, write
from turingbench.essay_discriminator import frozen


def load_credential(path, label, profile_id, folder):
    """Read only the user-selected key into this process; never persist its value."""
    plan = frozen(folder / "plan.json")
    selected = [p for p in plan["profiles"] if p["id"] == profile_id]
    if len(selected) != 1:
        raise Invalid("Choose a profile from the frozen plan for the credential file")
    api_profile = audit_api.validate_profile(selected[0])
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise Invalid("Cannot read the explicitly supplied credential file") from None
    matches = re.findall(r"^\s*" + re.escape(label) + r"\s*[:：=]\s*(sk-[A-Za-z0-9_-]+)\s*$", content, re.I | re.M)
    if len(matches) != 1:
        raise Invalid("Credential file needs exactly one line with the requested label")
    os.environ[api_profile["key_env"]] = matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--profiles", type=Path, help="Explicit profile JSON; no secrets, only key environment names")
    prep.add_argument("--variants", nargs="+", choices=("q3", "adapted"), default=["adapted"])
    prep.add_argument("--max-calls", type=int, default=20)
    prep.add_argument("--max-tokens", type=int, default=4096)
    prep.add_argument("--strict-json", action="store_true", help="Separate native-schema trial, not prompt ablation")
    for name in ("run", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("folder", type=Path)
        if name == "report":
            cmd.add_argument("--output", type=Path, help="Write an aggregate report without source text")
        else:
            cmd.add_argument("--credential-file", type=Path)
            cmd.add_argument("--credential-label", default="codex")
            cmd.add_argument("--credential-profile", help="Profile ID whose key is loaded into this process")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            profiles = read(args.profiles) if args.profiles else [audit_api.current_profile()]
            plan = audit_batch.prepare(read(args.dataset), args.output, profiles, args.variants,
                max_calls=args.max_calls, max_tokens=args.max_tokens, strict_json=args.strict_json)
            result = {"output": str(args.output), "planned_calls": plan["planned_calls"],
                      "max_output_tokens_total": plan["max_output_tokens_total"],
                      "credential_profiles_missing": [p["id"] for p in profiles
                          if not os.environ.get(p["key_env"])]}
        elif args.action == "run":
            if args.credential_file:
                if not args.credential_profile:
                    raise Invalid("--credential-file requires --credential-profile")
                load_credential(args.credential_file, args.credential_label, args.credential_profile, args.folder)
            result = audit_batch.run(args.folder)
        else:
            result = audit_batch.report(args.folder)
            if args.output:
                if args.output.exists():
                    raise Invalid("Report output already exists")
                write(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (Invalid, FileExistsError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
