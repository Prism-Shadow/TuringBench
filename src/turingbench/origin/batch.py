"""Line-by-line analysis of a trusted local manifest, reusing the detector and keeping errors local."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path, PureWindowsPath

from . import brief, classify
from .counts import NAMES as ORIGIN_DOMAINS

COMPACT = (
    "domain",
    "domain_zh",
    "engine",
    "decision",
    "conclusion",
    "flags",
    "probability",
    "balanced_probability",
    "estimates",
    "prior",
    "page",
    "brief",
)
KINDS = {"text", "file", "panels"}


def local_file(root, name):
    if not isinstance(name, str) or not name.strip() or ":" in name or "\0" in name:
        raise ValueError("需要本地相对路径")
    windows = PureWindowsPath(name)
    if windows.anchor or ".." in windows.parts:
        raise ValueError("路径超出清单目录")
    p = (root / name).resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("路径超出清单目录")
    return p


def unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("同一行有重复字段")
    return data


def observe(raw, root, default_domain=None):
    row = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    if (
        not isinstance(row, dict)
        or len(KINDS.intersection(row)) != 1
        or row.keys() - KINDS - {"domain", "page"}
    ):
        raise ValueError("每行只读一份材料")
    d = row.get("domain", default_domain or "auto")
    if d == "auto":
        d = None
    elif not isinstance(d, str) or d not in ORIGIN_DOMAINS:
        raise ValueError("未知领域")
    if "file" in row:
        path = local_file(root, row["file"])
        page = row.get("page", 1)
        if type(page) is not int or page < 1 or ("page" in row and path.suffix.lower() != ".pdf"):
            raise ValueError("页码用于 PDF")
        return classify.file_observation(path, d, page)
    if "page" in row:
        raise ValueError("页码用于 PDF")
    if "text" in row:
        return classify.text_observation(row["text"], d)
    names = row["panels"]
    if d not in (None, "storyboard") or not isinstance(names, list) or not 6 <= len(names) <= 8:
        raise ValueError("分镜需要六到八张图片")
    return classify.panel_observation([local_file(root, s) for s in names])


def analyze(detector, raw, root, prior, domain, full):
    try:
        item = observe(raw, root, domain)
    except FileNotFoundError:
        return dict(error="找不到材料文件")
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError, OSError):
        return dict(error="请检查材料、领域、路径、页码和清单格式")
    result = brief.attach(detector.predict(item, prior))
    if not full:
        result = {key: result[key] for key in COMPACT if key in result}
    return dict(result=result)


def run(detector, manifest, destination, *, prior=0.5, domain=None, full=False):
    if not math.isfinite(prior) or not 0 < prior < 1:
        raise ValueError("先验概率应当在 0 与 1 之间")
    manifest = Path(manifest).resolve(strict=True)
    if not manifest.is_file() or not manifest.stat().st_size:
        raise ValueError("需要非空的本地 JSONL 清单")
    counts = Counter()
    with manifest.open("rb") as src, Path(destination).open("xb") as out:
        for n, raw in enumerate(src, 1):
            try:
                row = analyze(detector, raw, manifest.parent, prior, domain, full)
                encoded = json.dumps(dict(line=n, **row), ensure_ascii=False, allow_nan=False).encode("utf8")
            except ImportError:
                row = dict(line=n, error="缺少所需依赖")
                encoded = json.dumps(row, ensure_ascii=False).encode("utf8")
            except Exception as exc:
                # Some decoder errors include input, full paths, or text snippets. Keep only the type.
                row = dict(line=n, error=f"无法分析，请检查材料类型、模型和依赖（{type(exc).__name__}）")
                encoded = json.dumps(row, ensure_ascii=False).encode("utf8")
            out.write(encoded + b"\n")
            out.flush()
            counts["error" if "error" in row else row["result"]["decision"]] += 1
    return counts
