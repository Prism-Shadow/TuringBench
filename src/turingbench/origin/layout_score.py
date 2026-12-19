"""Score a constrained three-block placement. The document text never enters the statistical model."""

from __future__ import annotations

import math

import numpy as np

from .catalog import ARTIFACTS, load_json
from .conference_eval import GRID, evaluate
from .page_detail import geometry

VERSION = "wireframe-f1"
FILE = ARTIFACTS / "placements.json"
LABELS = {
    "among": "三块相互覆盖",
    "fixed": "与其他文字覆盖",
    "pictures": "与图像覆盖",
    "aligned": "左右边同侧对齐",
    "separated": "与其他文字有间距",
    "space": "放得下小方块的空白",
    "center": "首块中心距页顶",
    "lead": "首块比另外两块靠上",
    "emphasis": "字号突出时的高度差",
    "span": "三块中心纵向跨度",
}
NAMES = tuple(LABELS)
ALPHA = 0.05
THRESHOLD = 0.8


def snap(r):
    moving = np.asarray(r["moving"], float)
    wh = moving[:, 2:]
    free = 1 - wh
    if moving.shape != (3, 4) or np.any(wh <= 0) or np.any(free <= 0):
        raise ValueError("Unexpected text box dimensions")
    return np.rint(np.clip(moving[:, :2] / free, 0, 1) * GRID) / GRID * free


def measures(r, coords):
    moving = np.asarray(r["moving"], float)
    pictures = np.asarray(r["figures"], float).reshape(-1, 4)
    coords = np.asarray(coords, float)
    geo = geometry(r, coords)
    # All retained measurements depend on the proposed positions and block sizes only.
    proposed = evaluate(
        np.column_stack((np.zeros((3, 2)), moving[:, 2:])), np.array(r["fixed"]), pictures, coords
    )
    y = coords[:, :, 1] + moving[None, :, 3] / 2
    gap = y[:, 1:].min(axis=1) - y[:, 0]
    strength = int(r["font"][0] >= 1.2 * r["font"][1])
    features = np.column_stack(
        (
            np.log1p(proposed["among_moved"]),
            np.log1p(proposed["with_fixed"]),
            np.log1p(proposed["figure_overlap"]),
            proposed["aligned"],
            geo["separated"],
            geo["open_space"],
            y[:, 0],
            gap,
            gap * strength,
            np.ptp(y, axis=1),
        )
    )
    if features.shape != (len(coords), len(NAMES)) or not np.isfinite(features).all():
        raise ValueError("Unexpected placement vector")
    return features


def expit(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def tail(params, value):
    maxima = params["maxima"]
    return (1 + sum(z >= value for z in maxima)) / (len(maxima) + 1)


def contributions(params, x):
    if list(NAMES) != params["columns"]:
        raise ValueError("Different feature schema")
    parts = [
        (float(v) - m) / s * w
        for v, m, s, w in zip(x, params["mean"], params["scale"], params["w"], strict=True)
    ]
    return parts, float(params["bias"] + math.fsum(parts))


def evaluate_one(params, x):
    parts, score = contributions(params, x)
    p = expit(score)
    t = tail(params, score)
    alert = len(params["maxima"]) >= 19 and p >= THRESHOLD and t <= ALPHA
    return dict(score=score, probability=p, tail=t, alert=alert, parts=parts)


def score_page(spec, params):
    positions = snap(spec)
    (x,) = measures(spec, positions[None, :, :])
    out = evaluate_one(params, x)
    out["reference_authors"] = len(params["maxima"])
    out["features"] = [
        dict(
            name=k,
            label=LABELS[k],
            value=float(x[i]),
            center=params["mean"][i],
            contribution=v,
            neutral=expit(out["score"] - v),
        )
        for i, (k, v) in enumerate(zip(NAMES, out.pop("parts"), strict=True))
    ]
    out["intercept"] = params["bias"]
    out["geometry"] = {
        "aspect": spec["aspect"],
        "fixed": spec["fixed"],
        "figures": spec["figures"],
        "original": spec["moving"],
        "snapped": [p + box[2:] for p, box in zip(positions.tolist(), spec["moving"], strict=True)],
    }
    return out


def parameters(d):
    saved = load_json(FILE)
    if saved["version"] != VERSION or saved["labels"] != LABELS:
        raise ValueError("Incompatible placement parameters")
    return saved["domains"][d]["full"]


def read_layout(page, d):
    """Keep this optional reading separate from the image features and probability."""
    from .conference import layout

    if page.rotation or min(page.rect.width, page.rect.height) <= 1:
        return {"reason": "旋转页或页面尺寸不符合线框提取条件。"}
    aspect = page.rect.width / page.rect.height
    if not 0.3 <= aspect <= 3 or d == "slide-aesthetics" and not 1.1 <= aspect <= 2.2:
        return {"reason": "这页的宽高比超出会议材料的范围。"}
    spec = layout(page)
    if not spec:
        return {
            "reason": "需要可解析的水平文字、三个主要文字块和至少一块固定文字。扫描页没有可供测量的文字框。"
        }
    if len(spec[1]["figures"]) > 500:
        return {"reason": "图像框过多，无法与这批历史材料对照。"}
    out = score_page(spec[1], parameters(d))
    out["warning"] = "接近实验中的自动重排" if out["alert"] else "判断自动重排的证据不足"
    out["note"] = (
        "另用会议资料比较三块文字的位置。两类各半，页面吸附到同一格点。"
        "只针对两款模型的指定重排任务，不能说明整页或文字由谁创作。这个分数单列。换成按重叠面积搜索的自动排版时，163 张留出页全部漏过。"
    )
    return out
