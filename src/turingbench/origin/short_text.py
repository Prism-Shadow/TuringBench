"""A second calibration for the frozen raw-text reader. See SHORT_PLAN.md."""

from __future__ import annotations

import math
from functools import lru_cache

from . import segments, writing
from .catalog import ARTIFACTS, RESULTS, load_json, schema, sha256
from .common import uid

FOLDER = ARTIFACTS / "short-text"
VERSION = "length-robust-1"
VIEWS = ("native", "first12", "first24", "first48", "first96", "middle48", "stripped")
ANCHORS = (12, 48, 192)


def middle(text, n=48):
    matches = list(writing.TOKEN.finditer(text))
    if len(matches) <= n:
        return text
    start = (len(matches) - n) // 2
    end = start + n - 1
    return text[matches[start].start() : matches[end].end()]


def versions(text):
    return {
        "native": text,
        **{f"first{n}": writing.prefix(text, n) for n in (12, 24, 48, 96)},
        "middle48": middle(text),
        "stripped": writing.stripped(text),
    }


def describe(text):
    text = writing.clean(text)
    return [
        len(writing.TOKEN.findall(text)),
        int(not writing.PUNCT.search(text)),
        int(not writing.END.search(text)),
    ]


def positions(description):
    n, plain, incomplete = description
    t = max(0.0, min(2.0, math.log2(max(n, 1) / ANCHORS[0]) / 2))
    left = max(0.0, 1.0 - t)
    right = max(0.0, t - 1.0)
    return [left, 1 - left - right, right, plain, incomplete]


def division(groups):
    groups = sorted(set(groups), key=lambda g: uid(VERSION, g))
    return {g: ("curve" if i < len(groups) // 2 else "tail") for i, g in enumerate(groups)}


def fit(y, z, desc):
    """Positive-slope interpolation. A source has total weight 1 even when duplicated."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if not len(z) or not len(z) == len(y) == len(desc) or not np.isfinite(z).all() or y.mean() != 0.5:
        raise ValueError("Unbalanced or incomplete calibration")
    loc = float(z.mean())
    scale = float(z.std())
    if scale < 1e-9:
        return dict(location=loc, scale=1.0, coefficient=[0.0] * 8)
    x = np.array([positions(t) for t in desc], dtype=float)
    matrix = np.column_stack([x, x[:, :3] * ((z - loc) / scale)[:, None]])

    def objective(theta):
        penalty = theta.copy()
        penalty[:3] -= theta[:3].mean()
        logits = matrix @ theta
        loss = np.logaddexp(0, (1 - 2 * y) * logits).sum() / len(VIEWS) + 0.5 * penalty @ penalty
        gradient = matrix.T @ (expit(logits) - y) / len(VIEWS) + penalty
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(8),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 5 + [(0, None)] * 3,
        options=dict(ftol=1e-12, maxiter=800),
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(location=loc, scale=scale, coefficient=result.x.tolist())


def linear(a, b):
    # Keep the accumulation order of the reference run. Python 3.12+ uses a
    # different sum() for floats, which can break strict ties at the tail.
    value = 0.0
    for i, j in zip(a, b, strict=True):
        value += i * j
    return value


def parameters(curve, description):
    b = curve["coefficient"]
    x = positions(description)
    slope = linear(b[5:], x[:3]) / curve["scale"]
    intercept = linear(b[:5], x) - slope * curve["location"]
    return dict(slope=slope, offset=intercept)


def mapping(cfg, description):
    c = parameters(cfg["curve"], description)
    flags = list(cfg.get("blockers", []))
    if c["slope"] <= 0 and "flat" not in flags:
        flags.append("flat")
    return dict(**c, blockers=flags, high=cfg["high"], low=cfg["low"])


@lru_cache(maxsize=12)
def artifacts(d):
    if d not in writing.TEXT_DOMAINS:
        raise ValueError("此项复核限中英文文字")
    cfg = load_json(FOLDER / f"{d}.json")
    if (
        cfg["version"] != VERSION
        or cfg["input"] != schema(d)["sha256"]
        or cfg["model"] != sha256(segments.ADAPTER / "adapter_model.safetensors")
    ):
        raise ValueError("短文本校准与输入或模型不一致")
    result = load_json(RESULTS / "short-text" / f"{d}.json")
    main = next(
        r
        for r in result["scores"]
        if r["split"] == "test" and r["view"] == "native" and r["engine"] == "review"
    )
    return cfg, main
