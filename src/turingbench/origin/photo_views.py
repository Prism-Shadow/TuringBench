"""Fixed image transforms and two frozen, local feature encoders for the optional photo review."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import ARTIFACTS, RELEASE, load_json, sha256
from .pixels import jpeg
from .realism import normalize

BACKBONES = ("dino", "clip")
HOME = ARTIFACTS / "photo-review"
CHANGES = ("native", "jpeg", "half", "crop")
STRESS = ("native", "half", "twice")
SIZES = {"dino": 384, "clip": 768}
SIDE = 224
REVISION = "photo-view-1"


def square(rgb, ratio=1.0):
    h, w = rgb.shape[:2]
    n = max(1, round(min(w, h) * ratio))
    i, j = (h - n) // 2, (w - n) // 2
    return rgb[i : i + n, j : j + n]


def resize(rgb, n, mode):
    return np.asarray(Image.fromarray(rgb).resize((n, n), mode))


def view(rgb):
    return resize(square(rgb), SIDE, Image.Resampling.BICUBIC)


def current(rgb):
    return {"native": rgb, "jpeg": jpeg(rgb, 78), "half": normalize(rgb)}


def held(rgb, main):
    data = current(rgb)
    if main:
        data["crop"] = jpeg(resize(square(rgb, 0.8), 384, Image.Resampling.BICUBIC), 90)
    data["twice"] = jpeg(resize(data["half"], 448, Image.Resampling.BILINEAR), 60)
    for k in ("half", "twice"):
        versions = current(data[k])
        for transform in ("jpeg", "half"):
            data[k + "_" + transform] = versions[transform]
    return data


def snapshot(alias):
    if alias not in BACKBONES:
        raise ValueError("Unrecognized image encoder")
    return load_json(RELEASE / "sources/models.json")[alias]


def checkpoint(alias):
    info = snapshot(alias)
    return Path(os.getenv("TB_MODELS", "models")) / info["id"].split("/")[-1]


def check(alias):
    root = checkpoint(alias)
    files = {r["name"]: r for r in snapshot(alias)["files"]}
    for k in ("model.safetensors", "config.json", "preprocessor_config.json"):
        if not (root / k).is_file():
            raise ValueError(f"缺少 {alias} 视觉权重，请先下载固定版本")
        if sha256(root / k) != files[k]["sha256"]:
            raise ValueError(f"{alias} 视觉编码器版本不一致")
    return root


class Encoder:
    """Frozen, no text tower, no auto-downloading, no remote modeling code."""

    def __init__(self, alias, device):
        import torch
        from transformers import CLIPVisionModelWithProjection, Dinov2Model

        root = check(alias)
        cfg = load_json(root / "preprocessor_config.json")
        cls = Dinov2Model if alias == "dino" else CLIPVisionModelWithProjection
        self.alias = alias
        self.device = device
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = (
            cls.from_pretrained(
                root,
                local_files_only=True,
                use_safetensors=True,
                dtype=self.dtype,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.mean = torch.tensor(cfg["image_mean"], device=device).reshape(1, 3, 1, 1)
        self.std = torch.tensor(cfg["image_std"], device=device).reshape(1, 3, 1, 1)

    def __call__(self, x):
        import torch

        if x.dtype != np.uint8 or x.ndim != 4 or x.shape[1:] != (SIDE, SIDE, 3):
            raise ValueError("Incorrect photo pack")
        with torch.inference_mode():
            v = torch.from_numpy(x if x.flags.writeable else x.copy()).to(self.device)
            v = (v.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            output = self.model(pixel_values=v.to(self.dtype))
            a = output.last_hidden_state[:, 0] if self.alias == "dino" else output.image_embeds
            n = SIZES[self.alias]
            if a.shape != (len(x), n):
                raise ValueError("Unexpected visual representation")
            return (torch.nn.functional.normalize(a.float(), dim=-1) * n**0.5).cpu().numpy()
