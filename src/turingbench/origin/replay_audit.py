"""Recheck saved offline runs, binding reports to individual published and reproduced files."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from . import replicate
from .catalog import load_json, save_json, sha256
from .common import RELEASE

OUT = RELEASE / "results" / "replication.json"
DOCUMENT = RELEASE / "REPLICATION.md"
HEX = re.compile("[0-9a-f]{64}")
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}")
META = ("python", "numpy", "scipy")


def counts(entries):
    identical = sum(r["sha256"] == r["recomputed"] for r in entries.values())
    return dict(
        files=len(entries),
        identical=identical,
        numeric=len(entries) - identical,
        differences=[],
        max_difference=max(r["delta"] for r in entries.values()),
    )


def file_record(reference, replay):
    if replay.is_symlink() or not replay.is_file() or replay.samefile(reference):
        raise ValueError("A separate result is required")
    status, delta = replicate.validate(reference, replay)
    info = dict(sha256=sha256(reference), recomputed=sha256(replay), delta=delta)
    if (info["sha256"] == info["recomputed"]) != (status == "identical"):
        raise ValueError("Changed output during comparison")
    return info


def collect(runs):
    plans = replicate.plan()
    checked = {}
    versions = None
    if not runs:
        raise ValueError("Select at least one saved run")
    for run in runs:
        path = run.resolve()
        if path.is_relative_to(RELEASE.resolve()):
            raise ValueError("Choose a separate verification directory")
        data = load_json(path / "verification.json")
        env = {k: data[k] for k in META}
        if versions and env != versions:
            raise ValueError("Report each environment separately")
        versions = env
        if not data["analyses"] or set(data["analyses"]) & set(data.get("not_verified", [])):
            raise ValueError("Check the analysis list")
        for key, old in data["analyses"].items():
            if key not in plans or key in checked or old["differences"]:
                raise ValueError(f"Failed, repeated or unknown analysis {key}")
            entries = {
                p.as_posix(): file_record(RELEASE / p, path / p) for p in replicate.outputs(plans[key][1])
            }
            if old != counts(entries):
                raise ValueError(f"Run summary disagrees for {key}")
            checked[key] = entries
    return dict(versions=versions, analyses=checked)


def verify(report, *, complete):
    versions = report["versions"]
    if set(versions) != set(META) or any(not VERSION.fullmatch(v) for v in versions.values()):
        raise ValueError("Invalid version information")
    todo = replicate.plan()
    done = report["analyses"]
    if not done or set(done) - set(todo) or (complete and set(done) != set(todo)):
        raise ValueError("Expected the selected set of analyses")
    out = {}
    for key, entries in done.items():
        if set(entries) != {p.as_posix() for p in replicate.outputs(todo[key][1])}:
            raise ValueError(f"Incomplete result set for {key}")
        for name, row in entries.items():
            delta = row["delta"]
            if (
                name in out
                or row["sha256"] != sha256(RELEASE / name)
                or not HEX.fullmatch(row["recomputed"])
                or type(delta) is not float
                or not math.isfinite(delta)
                or delta < 0
                or (row["recomputed"] == row["sha256"] and delta)
            ):
                raise ValueError(f"Inconsistent receipt for {name}")
            out[name] = row
    return counts(out)


def render(report, *, complete):
    total = verify(report, complete=complete)
    v = report["versions"]
    analyses = report["analyses"]
    plans = replicate.plan()
    missing = sorted(set(plans) - set(analyses))
    lines = [
        "# 独立目录复算记录",
        "",
        f"用 Python {v['python']}、NumPy {v['numpy']} 和 SciPy {v['scipy']}，"
        f"已逐项复算 {len(analyses)} / {len(plans)} 项统计分析，"
        f"共 **{total['files']} 个结果文件**。{total['identical']} 个文件的 SHA-256 完全相同。"
        f"另外 {total['numeric']} 个文件逐项比较通过，最大数值绝对差为 {total['max_difference']:.4g}。",
        "",
        "[逐文件记录](results/replication.json)存放发布版和复算版的两个摘要及最大绝对差。"
        "统计程序在独立的离线目录执行，每项启动前移除相应输出，再从发布的输入重建。"
        "各项用原版中间表，避免前一项的舍入差异传入后一项。"
        "汇总时再次从落盘文件计算摘要、比较内容并核对运行记录。",
        "",
        "JSON 的对象键、数组长度、类型和非浮点值必须一致。CSV 比较字段和行序，"
        "整数和标签逐字一致。浮点数以及 CSV 显式小数或科学计数法允许绝对或相对容差 1e-8。"
        "字节不同的文件可能仅有序列化或舍入差别。"
        "**本项检验公开统计的可计算性。** 它未独立收集原始材料、重新生成全部作品、训练模型"
        "或核实作者。相同代码可能重现相同错误。",
        "",
        "## 如何核对",
        "",
        "按[运行说明](REPRODUCE.md)准备 Python 环境。使用新的输出目录。",
        "",
    ]
    if missing:
        lines += [
            f"本次未核对 {len(missing)} 项。这些项目不计入上述统计。" + "、".join(f"`{k}`" for k in missing),
            "",
        ]
    selected = " --available" if missing else ""
    lines += [
        "```sh",
        f"python -m turingbench.origin.replicate{selected} --output ../origin24-check",
        f"python -m turingbench.origin.replay_audit ../origin24-check{' --partial' if missing else ''}",
        "```",
        "",
        "表内的文件数只统计复算目标。最后一列为该项所有文件的最大数值绝对差。"
        "分析名可以作为 `replicate` 的参数单独运行。",
        "",
        "| 分析 | 程序 | 文件数 | 字节相同 | 逐项相符但字节不同 | 最大差 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in plans:
        if key in analyses:
            c = counts(analyses[key])
            mod = plans[key][0].split()[0]
            lines.append(
                f"| `{key}` | [{mod}](../../src/turingbench/origin/{mod}.py) | "
                f"{c['files']} | {c['identical']} | {c['numeric']} | {c['max_difference']:.4g} |"
            )
    return "\n".join(lines) + "\n"


def check(*, complete=True):
    report = load_json(OUT)
    if DOCUMENT.read_text(encoding="utf-8") != render(report, complete=complete):
        raise ValueError("Stale replication document")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument("--partial", action="store_true", help="Permit incomplete analysis coverage")
    parser.add_argument("--publish", action="store_true", help="Write the report in this research checkout")
    args = parser.parse_args()
    if args.directories:
        record = collect(args.directories)
        text = render(record, complete=not args.partial)
        if args.publish:
            save_json(OUT, record)
            DOCUMENT.write_text(text, encoding="utf-8", newline="\n")
            check(complete=not args.partial)
        print(text.splitlines()[2])
    elif args.publish:
        parser.error("Supply an independent verification directory to publish a report")
    else:
        check(complete=not args.partial)
        print("Stored replay records agree with the current published results.")
