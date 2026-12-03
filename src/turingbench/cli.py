"""Command line entry points; failures never emit a fabricated reward."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import blind, protocol, quality, scoring
from .io import Invalid, read, write


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="turingbench")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate-suite")
    p.add_argument("tasks", type=Path)
    p = sub.add_parser("bundle")
    for name in ("task", "candidate", "reference", "public_dir", "private_key"):
        p.add_argument(name, type=Path)
    p.add_argument("--fixture", action="store_true", help="Explicitly mark non-publishable engineering evidence")
    p = sub.add_parser("quality")
    for name in ("task", "artifact", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--capture-key", type=Path)
    p = sub.add_parser("score")
    for name in ("public_dir", "private_key", "votes", "candidate", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--panel", choices=["human", "model"], required=True)
    p.add_argument("--min-raters", type=int, default=3)
    p.add_argument("--capture-key", type=Path)
    p = sub.add_parser("aggregate")
    for name in ("records", "expected_tasks", "output"):
        p.add_argument(name, type=Path)
    p = sub.add_parser("run-model")
    p.add_argument("task", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--skill", type=Path)
    p.add_argument("--max-tokens", type=int, default=4096)
    p = sub.add_parser("judge-text")
    p.add_argument("public_dir", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("render-html")
    p.add_argument("task", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--producer-id", required=True)
    p = sub.add_parser("render-video")
    for name in ("task", "clip", "storyboard", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--producer-id", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-suite":
            items = protocol.suite(args.tasks)
            result = {"status": "valid", "tasks": len(items), "domains": sorted({t["domain"] for t in items}),
                      "splits": {s: sum(t["split"] == s for t in items) for s in ("train", "val", "test")}}
        elif args.command == "bundle":
            result = blind.build(read(args.task), args.candidate, args.reference, args.public_dir, args.private_key, fixture=args.fixture)
            result = {"pair_id": result["pair_id"], "fixture_only": result["fixture_only"]}
        elif args.command == "quality":
            result = quality.check(protocol.task(read(args.task)), protocol.artifact(args.artifact), args.artifact.parent,
                                   capture_key=args.capture_key.read_bytes() if args.capture_key else None)
            write(args.output, result)
        elif args.command == "score":
            pair, private = read(args.public_dir / "pair.json"), read(args.private_key)
            candidate = protocol.artifact(args.candidate)
            # Bind quality evidence to the actual candidate shown to judges.
            shown = pair["slots"][private["candidate_slot"]]["assets"]
            if [a["sha256"] for a in candidate["assets"]] != [a["sha256"] for a in shown]:
                raise Invalid("Quality candidate differs from the blinded candidate")
            gate = quality.check(private["task"], candidate, args.candidate.parent,
                                 capture_key=args.capture_key.read_bytes() if args.capture_key else None)
            result = scoring.score(pair, private, read(args.votes), args.public_dir, gate, panel=args.panel, min_raters=args.min_raters)
            write(args.output, result)
        elif args.command == "aggregate":
            result = scoring.aggregate(read(args.records), read(args.expected_tasks))
            write(args.output, result)
        elif args.command == "run-model":
            from .model_api import Provider
            from .run import generate
            artifact = generate(protocol.task(read(args.task)), args.output, Provider.from_env(),
                                skill=args.skill.read_text(encoding="utf-8") if args.skill else "", max_tokens=args.max_tokens)
            result = {"status": "generated", "artifact": str(artifact)}
        elif args.command == "judge-text":
            from .judge import evaluate
            from .model_api import Provider
            if args.output.exists():
                raise Invalid("Judge output exists")
            verdict, receipt = evaluate(read(args.public_dir / "pair.json"), args.public_dir, Provider.from_env())
            write(args.output, verdict)
            write(args.output.with_suffix(".receipt.json"), receipt)
            result = {"status": "proxy_judged", "output": str(args.output)}
        elif args.command == "render-html":
            from .render import html_artifact
            output = html_artifact(args.source, protocol.task(read(args.task)), args.output,
                                   {"type": "model", "id": args.producer_id})
            result = {"artifact": str(output)}
        else:
            from .render import video_artifact
            output = video_artifact(args.clip, args.storyboard, protocol.task(read(args.task)), args.output,
                                    {"type": "model", "id": args.producer_id})
            result = {"artifact": str(output)}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (Invalid, OSError, UnicodeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc), "reward": None}, ensure_ascii=False), file=sys.stderr)
        return 2
