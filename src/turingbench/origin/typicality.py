"""Post-score distance from both training populations. No author claims, probability updates or label overrides."""

from __future__ import annotations

import math
from bisect import bisect_left
from functools import lru_cache

from .catalog import ARTIFACTS, DOMAINS, RESULTS, load_json, vector

ROOT = ARTIFACTS / "typicality"
OUT = RESULTS / "typicality"
VERSION = "class-distance-1"
REGULARIZER = 0.1
SIDES = ("human", "model")
CUTOFF = 0.05
DIGITS = 6


def domains(family):
    if family == "main":
        return tuple(DOMAINS)
    if family == "counts":
        from .counts import NAMES

        return NAMES
    raise ValueError("Unknown measurement population")


def path(family, d):
    if d not in domains(family):
        raise ValueError("No such distance reference")
    return ROOT / family / (d + ".json")


def split(features):
    center = features["centering"]
    scale = features["scaling"]
    return [i for i in range(len(center)) if scale[i] > 0]


def tail(bank, distance):
    n = len(bank)
    if n == 0 or not math.isfinite(distance) or distance < 0:
        raise ValueError("Missing or invalid calibration distance")
    k = n - bisect_left(bank, distance)
    return dict(no_closer=k, rank=(k + 1) / (n + 1))


def status(groups, h, m):
    if not groups or not (0 < h <= 1 and 0 < m <= 1):
        raise ValueError("Invalid grouping or rank")
    if (groups + 1) * CUTOFF < 1:
        return "insufficient"
    return "far" if max(h, m) <= CUTOFF else "ordinary"


@lru_cache(maxsize=6)
def reference(family, d):
    from .counts import definition

    spec = load_json(path(family, d))
    n = spec["cal_groups"]
    if (
        spec["version"] != VERSION
        or spec["domain"] != d
        or spec["family"] != family
        or spec["columns"] != list(definition(d)["columns"])
        or len(spec["scaling"]) != len(spec["columns"])
        or len(spec["centering"]) != len(spec["columns"])
    ):
        raise ValueError("Feature space changed")
    q = len(split(spec))
    if (
        len(spec["precision"]) != q
        or not q
        or any(len(line) != q or line[j] <= 0 for j, line in enumerate(spec["precision"]))
    ):
        raise ValueError("Wrong precision matrix")
    for key in SIDES:
        a = spec[key]
        if len(a["center"]) != q or len(a["bank"]) != n or sorted(a["bank"]) != a["bank"] or not n:
            raise ValueError("Invalid calibration ranks")
    return spec


def compare(z, precision, ref):
    """(Pu)_j squared / P_jj equals the drop after marginalizing column j."""
    diff = [v - b for v, b in zip(z, ref["center"], strict=True)]
    scores = [math.fsum(a * b for a, b in zip(row, diff, strict=True)) for row in precision]
    distance = round(math.fsum(a * b for a, b in zip(scores, diff, strict=True)), DIGITS)
    drop = [v * v / precision[i][i] for i, v in enumerate(scores)]
    j = max(range(len(diff)), key=drop.__getitem__)
    return dict(squared=distance, **tail(ref["bank"], distance), index=j, drop=round(drop[j], DIGITS))


def report(family, d, x, automated=False):
    from .counts import definition

    ref = reference(family, d)
    if len(x) != len(ref["columns"]) or any(not math.isfinite(v) for v in x):
        raise ValueError("Invalid measurement row")
    active = split(ref)
    baseline = ref["centering"]
    scale = ref["scaling"]
    changes = [k for j, k in enumerate(ref["columns"]) if not scale[j] and x[j] != baseline[j]]
    z = [math.asinh((x[j] - baseline[j]) / scale[j]) for j in active]
    rows = {}
    for key in SIDES:
        t = compare(z, ref["precision"], ref[key])
        j = active[t.pop("index")]
        name = ref["columns"][j]
        t.update(field=name, description=definition(d)["description"][name], value=x[j])
        rows[key] = t
    groups = ref["cal_groups"]
    flag = status(groups, rows["human"]["rank"], rows["model"]["rank"])
    msg = {
        "insufficient": "校准来源组太少，无法用 5% 的门槛识别远离两类参照的材料。",
        "far": "该素材的测量组合与两类训练材料都相距较远，来源估计可能失效。请先核实领域和处理过程。",
        "ordinary": "这项检查未发现素材同时远离两类参照。换来源或写作条件仍会出现误判。",
    }[flag]
    if changes:
        msg += f"另有 {len(changes)} 项与训练时的恒定值不同，没有计入距离。"
    if automated:
        msg += "这里沿用自动推荐的领域，选错领域也会影响比较。"
    note = (
        f"同领域训练 {ref['training']:,} 对。每个校准组取一题，共 {groups:,} 组。"
        f"按距离从远到近计算的加一尾部比例，人类侧 {rows['human']['rank']:.2%}，"
        f"模型侧 {rows['model']['rank']:.2%}。这两项不能当作来源概率。"
    )
    return dict(
        family=family,
        training=ref["training"],
        groups=groups,
        state=flag,
        constant_changes=changes,
        **rows,
        message=msg,
        note=note,
    )


def attach(prediction, measurements):
    """Single place for CLI, live browser, and saved readings. Never modify the decision."""
    from .counts import definition

    if measurements is None:
        return prediction
    d = prediction["domain"]
    family = "counts" if prediction["engine"] in ("archive", "counts") else "main"
    x = vector(definition(d)["columns"], measurements)
    return dict(prediction, typicality=report(family, d, x, bool(prediction["candidates"])))


def lines(result):
    info = result.get("typicality")
    if not info:
        return []
    text = [info["message"], info["note"]]
    if info["state"] == "far":
        for side, tag in zip(SIDES, ("人类", "模型"), strict=True):
            row = info[side]
            text.append(
                f"与{tag}参照比较，移除「{row['description']}」对距离平方影响最大，"
                f"由 {row['squared']:.2f} 减少 {row['drop']:.2f}。仅表示组合差异，不改变来源分数。"
            )
    return text
