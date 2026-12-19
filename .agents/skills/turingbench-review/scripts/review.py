"""Run the pinned local detectors and report their evidence without copying full inputs."""

import argparse
import json
import os
import sys
from pathlib import Path


def checkout(explicit):
    if explicit or os.getenv("TB_ROOT"):
        options = [Path(explicit or os.environ["TB_ROOT"])]
    else:
        options = [*Path(__file__).resolve().parents, Path.cwd(), Path.cwd() / "TuringBench"]
    for root in options:
        if (root / "src/turingbench/origin/classify.py").is_file() and (
            root / "research/origin24/MODEL.md"
        ).is_file():
            return root.resolve()
    raise ValueError("请用 --root 指向 TuringBench 仓库，或设置 TB_ROOT")


def select(record, *names):
    return {k: record[k] for k in names if k in record}


def compact(result, excerpts=False):
    from turingbench.origin.brief import attach

    info = attach(result)
    report = select(
        info,
        "domain",
        "domain_zh",
        "engine",
        "reader",
        "prior",
        "decision",
        "conclusion",
        "probability",
        "flags",
        "clipped",
        "evidence_note",
        "caution",
        "limits",
    )
    report["routing"] = "auto" if info.get("candidates") else "fixed"
    report["checks"] = info["brief"]["highlights"]
    report["evidence"] = {}
    for direction, items in info["evidence"].items():
        details = []
        for item in items:
            if "fragment" in item:
                record = select(item, "fragment", "without", "probability_change")
                if excerpts:
                    record.update(select(item, "excerpt"))
            else:
                # The reference engine's raw additive effect and a LoRA deletion have different units.
                record = select(item, "measurement", "value", "key")
                if info["engine"] == "reference":
                    record.update(select(item, "effect"))
                else:
                    test = item.get("ablation") or {}
                    if test.get("status") != "consistent":
                        continue
                    record["ablation"] = select(test, "status", "without")
            details.append(record)
        report["evidence"][direction] = details[:2]
    if ending := info.get("ending_check"):
        report["ending_check"] = select(
            ending, "action", "mark", "counterfactual", "conclusion", "changed", "opposite"
        )
    if group := info.get("group_check"):
        report["group_check"] = group.get("description")
    if advice := info["brief"].get("review_step"):
        report["manual_review"] = advice
    if context := info.get("typicality"):
        report["typicality"] = context.get("state")
    return report


def analyze(args):
    root = checkout(args.root)
    os.environ["TB_ROOT"] = str(root)
    os.environ.setdefault("TB_MODELS", str(root / "models"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(root / "src"))
    from turingbench.origin.classify import Detector, file_observation, text_observation

    if args.compare and (not args.domain or args.domain == "auto"):
        raise ValueError("比较两版需 --domain 明确指定同一领域")
    if args.compare == "-" and args.file == "-":
        raise ValueError("标准输入只能使用一次")
    domain = None if args.domain == "auto" else args.domain

    def observe(name):
        if name == "-":
            return text_observation(sys.stdin.buffer.read(160004).decode("utf-8-sig"), domain)
        return file_observation(Path(name), domain)

    observations = [observe(args.file)]
    if args.compare:
        observations.append(observe(args.compare))
    if domain and any(obs[0] != domain for obs in observations):
        raise ValueError("材料与领域不匹配")
    detector = Detector(args.engine, args.device, args.base)
    reports = [compact(detector.predict(obs, args.prior), args.excerpts) for obs in observations]
    output = {"reports": reports}
    if len(reports) == 2:
        before, after = reports
        if before["domain"] != after["domain"] or before["engine"] != after["engine"]:
            raise ValueError("两次评测的领域或引擎不同")
        output["comparison"] = dict(
            change_percentage_points=100 * (after["probability"] - before["probability"]),
            decision_changed=before["decision"] != after["decision"],
            opposite={before["decision"], after["decision"]} == {"human", "model"},
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", help="本地素材路径或 -（UTF-8 标准输入）")
    p.add_argument("--root", type=Path)
    p.add_argument("--domain", default="auto")
    p.add_argument("--compare", help="同领域的另一份材料")
    p.add_argument("--engine", choices=("review", "reference"), default="review")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--base", type=Path, help="已下载的固定版本基础权重")
    p.add_argument("--prior", type=float, default=0.5)
    p.add_argument("--excerpts", action="store_true", help="允许显示模型实际评估的局部文本")
    args = p.parse_args()
    try:
        payload = analyze(args)
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        p.exit(2, f"复核未完成  {exc}\n")
