"""Independent photo corroboration, calibrated across four specified file histories.

The main detector and historical evaluation remain untouched. These scores must
not be multiplied, or interpreted as independent sources of proof.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import photo_views as views
from .catalog import load_json
from .decision import LABELS_ZH
from .evidence import calibrated

MODEL = views.HOME / "classifiers.json"
METHODS = (*views.BACKBONES, "ensemble")
ONLINE = ("native", "jpeg", "half")
DESCRIPTIONS = {"native": "当前文件", "jpeg": "JPEG 重存", "half": "缩至 256 像素后重存"}
NOTE = "同时检查两个冻结视觉编码器及两种再压缩版本。编码器和原模型共用训练来源，结果不能相乘。照片加工、画面内容和新生成器都会改变读数。"


def linear(spec, x):
    w = np.asarray(spec["weights"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(w) or not np.isfinite(x).all():
        raise ValueError("Unexpected photo representation")
    return x @ w + spec["intercept"]


def ratios(margins):
    a, b = (margins[name] for name in views.BACKBONES)
    return {**margins, "ensemble": (a + b) * 0.5}


def outcomes(p, prior_p, cal):
    if p > cal["high"] and min(p, prior_p) >= 0.8:
        return "model"
    if p < cal["low"] and max(p, prior_p) <= 0.2:
        return "human"
    return "uncertain"


def unanimous(votes):
    values = set(votes)
    return values.pop() if len(values) == 1 else "uncertain"


def result(calibrations, outputs, prior=0.5):
    records = []
    for i, key in enumerate(ONLINE):
        primary = calibrations["ensemble"]
        z = outputs["ensemble"][i]
        p = calibrated(z, primary)
        after = calibrated(z, primary, prior)
        records.append(
            dict(
                transform=key,
                description=DESCRIPTIONS[key],
                probability=after,
                balanced_probability=p,
                decision=outcomes(p, after, primary),
                individual={m: calibrated(outputs[m][i], calibrations[m], prior) for m in views.BACKBONES},
            )
        )
    decision = unanimous(v["decision"] for v in records)
    probabilities = [v["probability"] for v in records]
    return dict(
        engine="dino-clip",
        decision=decision,
        conclusion=LABELS_ZH[decision],
        probability=probabilities[0],
        prior=prior,
        range=[min(probabilities), max(probabilities)],
        views=records,
        note=NOTE,
    )


@lru_cache(maxsize=1)
def config():
    trained = load_json(MODEL)
    if trained["version"] != views.REVISION or trained["snapshots"] != {
        m: views.snapshot(m)["sha"] for m in views.BACKBONES
    }:
        raise ValueError("照片复核器的版本不一致")
    return trained


def available():
    return MODEL.is_file() and all(
        (views.checkpoint(m) / "model.safetensors").is_file() for m in views.BACKBONES
    )


class Reviewer:
    def __init__(self, device="cpu"):
        self.parameters = config()
        self.models = {m: views.Encoder(m, device) for m in views.BACKBONES}

    def analyze(self, rgb, prior=0.5):
        obs = views.current(rgb)
        x = np.stack([views.view(obs[k]) for k in ONLINE])
        z = ratios({m: linear(self.parameters["heads"][m], encoder(x)) for m, encoder in self.models.items()})
        return result(self.parameters["calibration"], z, prior)
