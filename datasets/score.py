"""Score one exported Origin24 kit using Python 3.12 and the standard library."""

import argparse
import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import fmean

FIELDS = {"text": "text", "features": "values", "genres": "values", "charts": "image"}
SLUG = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _file(root, name):
    """Only accept regular files under the kit, using portable relative paths."""
    path = root
    for part in name.split("/"):
        if not part or part.endswith((".", " ")) or any(c in part for c in "\\:\0"):
            raise ValueError(f"不安全的相对路径 {name!r}")
        path /= part
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"文件路径含链接 {name!r}")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"目录中缺少普通文件 {name!r}")
    return path


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("JSON 字段名重复")
    return obj


def _reject_constant(token):
    raise ValueError(f"非法 JSON 常量 {token}")


def _object(text, where):
    try:
        obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_constant)
    except ValueError as exc:
        raise ValueError(f"{where} 的 JSON 无效") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{where} 需要 JSON 对象")
    return obj


def _rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for i, text in enumerate(stream, 1):
            yield _object(text, f"{path.name} 第 {i} 行")


def _kit(root):
    m = _object(_file(root, "manifest.json").read_text(encoding="utf-8-sig"), "manifest.json")
    if not all(isinstance(m.get(k), str) and SLUG.fullmatch(m[k]) for k in ("track", "domain", "split")):
        raise ValueError("清单需要 track、domain 和 split")
    if m["track"] not in FIELDS or type(m.get("pairs")) is not int or m["pairs"] < 1:
        raise ValueError("清单的 track 或 pairs 无效")
    hashes = m.get("sha256")
    if not isinstance(hashes, dict) or not {"inputs.jsonl", "private/key.jsonl"} <= hashes.keys():
        raise ValueError("清单缺少输入或答案文件的 SHA-256")
    for name, digest in hashes.items():
        with _file(root, name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if not isinstance(digest, str) or actual != digest.lower():
            raise ValueError(f"{name} 的 SHA-256 校验失败")
    return m


def _finite(x):
    return type(x) is int or (type(x) is float and math.isfinite(x))


def _predictions(path, n):
    scores = {}
    for i, row in enumerate(_rows(path), 1):
        line = row.get("line")
        if type(line) is not int or not 1 <= line <= n or line in scores:
            raise ValueError(f"预测第 {i} 行的 line 无效或重复")
        if "error" in row or ("score" in row) == ("result" in row):
            raise ValueError(f"line={line} 需要 score 或 result.probability")
        result = row.get("result", {})
        if not isinstance(result, dict):
            raise ValueError(f"line={line} 的 result 无效")
        p = row.get("score", result.get("probability"))
        if not _finite(p) or not 0 <= p <= 1:
            raise ValueError(f"line={line} 需要 [0,1] 范围内的有限数值概率")
        domain = result.get("domain", row.get("domain"))
        if ("domain" in row or "domain" in result) and (
            not isinstance(domain, str) or row.get("domain", domain) != domain
        ):
            raise ValueError(f"line={line} 的预测领域无效")
        scores[line] = p, domain
    if len(scores) != n:
        raise ValueError(f"缺少 {n - len(scores)} 条预测")
    return scores


def _metrics(pairs):
    human = sorted(pair[0] for pair in pairs.values())
    # Mean of left and right ranks gives half credit for ties.
    ranks = sum(bisect_left(human, p[1]) + bisect_right(human, p[1]) for p in pairs.values())
    n = len(human)
    return {
        "pairs": n,
        "auc": ranks / (2 * n * n),
        "paired": fmean((p[1] > p[0]) + 0.5 * (p[1] == p[0]) for p in pairs.values()),
        "brier": fmean((p - y) ** 2 for pair in pairs.values() for y, p in pair.items()),
    }


def score(folder: Path, predictions: Path) -> dict:
    """Score higher probabilities as more model-like. Weight domains equally in macro."""
    root = folder.resolve()
    m = _kit(root)
    n = 2 * m["pairs"]
    scores = _predictions(predictions, n)
    field = FIELDS[m["track"]]
    groups = defaultdict(dict)
    shapes = {}
    inputs, key = _rows(root / "inputs.jsonl"), _rows(root / "private/key.jsonl")
    for i, (item, label) in enumerate(zip(inputs, key, strict=True), 1):
        d, case, y = (label.get(k) for k in ("domain", "case", "y"))
        if (
            i > n
            or type(label.get("line")) is not int
            or label["line"] != i
            or not isinstance(d, str)
            or not SLUG.fullmatch(d)
            or d == "all"
            or m["domain"] not in ("all", d)
            or d != item.get("domain")
            or not isinstance(case, str)
            or not case.strip()
            or type(y) is not int
            or y not in (0, 1)
        ):
            raise ValueError(f"第 {i} 行答案、领域或编号无效")
        val = item.get(field)
        if set(item) != {"domain", field} or not val:
            raise ValueError(f"第 {i} 行输入应只含 domain 和非空 {field}")
        if field == "values":
            if not isinstance(val, (dict, list)) or not all(
                map(_finite, val.values() if isinstance(val, dict) else val)
            ):
                raise ValueError(f"第 {i} 行特征向量无效")
            shape = frozenset(val) if isinstance(val, dict) else len(val)
            if shapes.setdefault(d, shape) != shape:
                raise ValueError(f"第 {i} 行特征与同域其他输入不一致")
        elif (
            not isinstance(val, str)
            or not val.strip()
            or (
                field == "image"
                and (val not in m["sha256"] or val == "inputs.jsonl" or val.startswith("private/"))
            )
        ):
            raise ValueError(f"第 {i} 行文本无效或图片未列入清单")
        p, domain = scores[i]
        pair = groups[d].setdefault(case, {})
        if domain not in (None, d) or y in pair:
            raise ValueError(f"第 {i} 行预测领域不匹配或同题标签重复")
        pair[y] = p
    if sum(map(len, groups.values())) != m["pairs"] or any(
        len(pair) != 2 for group in groups.values() for pair in group.values()
    ):
        raise ValueError("答案表缺少完整配对")
    domains = {d: _metrics(group) for d, group in sorted(groups.items())}
    macro = {k: fmean(row[k] for row in domains.values()) for k in ("auc", "paired", "brier")}
    return dict(
        track=m["track"],
        split=m["split"],
        domain=m["domain"],
        domains=domains,
        macro={"pairs": m["pairs"], **macro},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评测一个 Origin24 数据包上的来源概率")
    parser.add_argument("kit_dir", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(score(args.kit_dir, args.predictions), indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))
