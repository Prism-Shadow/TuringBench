"""Portable RGB-only measurements. File names, metadata, source sizes and labels are never used."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_NAMES = {
    "luma": "平均亮度",
    "contrast": "亮度标准差",
    "span": "九成像素的亮度跨度",
    "chroma": "平均色度",
    "chroma_sd": "色度波动",
    "clamp": "近黑或近白的像素比例",
    "luma_entropy": "亮度分布熵（比特）",
    "color_entropy": "粗分颜色熵（比特）",
    "top_color": "最大颜色区间占比",
    "neutral": "低色度像素占比",
    "edges": "强边缘比例",
    "diagonal": "斜向边缘比例",
    "flat": "近似平坦的像素占比",
    "rough": "二阶亮度变化均值",
    "rough_sd": "二阶亮度变化波动",
    "weak_edges": "弱边缘与全部边缘之比",
    "freq_hi": "高频能量占比",
    "freq_mid": "中频能量占比",
    "freq_axis": "沿水平或竖直频率轴的能量占比",
    "seam8": "八像素网格亮度跳变比",
    "seam2": "奇偶网格亮度跳变比",
    "smooth_resid": "平缓区域亮度残差",
    "corr_luma": "相邻亮度残差相关",
    "corr_rgb": "红蓝通道残差相关",
    "extrema": "局部亮度极值比例",
    "chroma_detail": "色差与亮度细节之比",
    "pixel_step": "相邻像素平均亮度差",
    "grain": "残差分布熵（比特）",
    "peak": "局部强边缘占比",
    "self_similarity": "水平镜像相似度",
    "edge_spread": "网格边缘密度标准差",
    "edge_gini": "网格边缘密度基尼系数",
    "empty_tiles": "低边缘密度网格占比",
    "center_mass": "中央区域边缘占比",
    "periphery": "外缘区域边缘占比",
    "axis_offset": "边缘重心距画面中心的相对距离",
    "row_cv": "逐行边缘密度变异系数",
    "col_cv": "逐列边缘密度变异系数",
    "busy_tiles": "高纹理网格占比",
    "tone_spread": "网格亮度标准差",
    "n_shapes": "每万像素可分离的小轮廓数",
    "shape_size": "小轮廓高度中位数（归一像素）",
    "shape_height_cv": "小轮廓高度变异系数",
    "ink_rows": "小轮廓覆盖行占比",
    "shape_rhythm": "小轮廓纵向投影集中度",
    "quiet_border": "四边中最空一边的边缘密度",
    "sym_vertical": "垂直镜像相似度",
    "shape_range": "小轮廓高度九十分位与中位之比",
}


def decode_rgb(source):
    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[-1] != 3 or source.dtype != np.uint8:
            raise ValueError("Expected 8-bit RGB")
        return source
    if isinstance(source, (str, Path, bytes)):
        if isinstance(source, bytes):
            source = BytesIO(source)
        with Image.open(source) as image:
            return decode_rgb(image)
    if source.width * source.height > 40_000_000:
        raise ValueError("Image too large. Please resize to < 40 MP.")
    image = ImageOps.exif_transpose(source)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        surface = Image.new("RGBA", rgba.size, "white")
        surface.alpha_composite(rgba)
        image = surface
    return np.asarray(image.convert("RGB"))


def jpeg(rgb, quality=78):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality, subsampling=2)
    return decode_rgb(buf.getvalue())


def entropy(counts):
    p = counts[counts > 0].astype(float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def signature(rgb):
    """A 63-bit perceptual fingerprint and a separate, small verification thumbnail."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scaled = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    freq = cv2.dct(scaled.astype(np.float32))[:8, :8].ravel()[1:]
    bits = np.packbits(freq > np.median(freq))
    return int.from_bytes(bits.tobytes(), "little"), cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean() + 1e-6))


def features(source, domain, *, audit=None):
    rgb = decode_rgb(source)
    original = rgb.shape[:2]
    h, w = rgb.shape[:2]
    if min(h, w) < 16 or max(w, h) / min(w, h) > 20:
        raise ValueError("Image too small or too elongated")
    photo = domain in ("photo", "photo-32")
    if photo:
        d = min(h, w)
        target = 32 if domain == "photo-32" else 512
        if h != target or w != target:
            rgb = np.asarray(
                Image.fromarray(rgb)
                .crop(((w - d) // 2, (h - d) // 2, (w - d) // 2 + d, (h - d) // 2 + d))
                .resize((target, target), Image.Resampling.LANCZOS)
            )
    else:
        ratio = 448 / max(w, h)
        rgb = cv2.resize(
            rgb,
            (round(w * ratio), round(h * ratio)),
            interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC,
        )
    h, w = rgb.shape[:2]
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = y.astype(np.float32)
    low, high = np.percentile(y, [5, 95])
    chroma = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    # Coarse colour bins and local brightness residuals.
    q = rgb.astype(np.uint16) >> 5
    colors = np.bincount((q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]).ravel(), minlength=512)
    bright = np.bincount(y.ravel(), minlength=256)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    mag = cv2.magnitude(grad_x, grad_y)
    edges = mag >= 40
    mask = mag >= 8
    n_edge = max(int(edges.sum()), 1)
    diag = np.minimum(np.abs(grad_x), np.abs(grad_y)) > 0.35 * mag
    gy = cv2.resize(gray, (min(128, w), min(128, h)), interpolation=cv2.INTER_AREA)
    gy = gy[: gy.shape[0] // 2 * 2, : gy.shape[1] // 2 * 2]
    energy = cv2.dct(gy) ** 2
    energy[0, 0] = 0
    a, b = np.ogrid[: gy.shape[0], : gy.shape[1]]
    radius = (a / gy.shape[0]) ** 2 + (b / gy.shape[1]) ** 2
    energy /= 1e-7 + energy.sum()
    d = dict(
        luma=gray.mean() / 255,
        contrast=gray.std() / 255,
        span=(high - low) / 255,
        chroma=chroma.mean() / 255,
        chroma_sd=chroma.std() / 255,
        clamp=np.mean((y < 5) | (y > 250)),
        luma_entropy=entropy(bright),
        color_entropy=entropy(colors),
        top_color=colors.max() / colors.sum(),
        neutral=np.mean(chroma < 22),
        edges=edges.mean(),
        diagonal=(diag & edges).sum() / n_edge,
        flat=np.mean(mag < 3),
        rough=lap.mean() / 255,
        rough_sd=lap.std() / 255,
        weak_edges=1 - edges.sum() / max(int(mask.sum()), 1),
        freq_hi=energy[radius >= 0.45].sum(),
        freq_mid=energy[(radius >= 0.06) & (radius < 0.45)].sum(),
        freq_axis=energy[(a == 0) | (b == 0)].sum(),
    )
    if photo:
        delta_h, delta_v = np.abs(np.diff(gray, axis=1)), np.abs(np.diff(gray, axis=0))
        step = 0.5 * (delta_h.mean() + delta_v.mean())

        def seam(k):
            return (0.5 * (delta_h[:, k - 1 :: k].mean() + delta_v[k - 1 :: k].mean()) + 0.25) / (step + 0.25)

        hp = gray - cv2.GaussianBlur(gray, (3, 3), 0)
        residual = rgb.astype(np.float32)
        residual -= cv2.GaussianBlur(residual, (3, 3), 0)
        flat = mag < 10
        peak = (gray > cv2.dilate(gray, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8))) | (
            gray < cv2.erode(gray, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8))
        )
        d.update(
            seam8=seam(8),
            seam2=seam(2),
            smooth_resid=(np.abs(hp) * flat).sum() / max(1, flat.sum()) / 255,
            corr_luma=corr(hp[:, 1:], hp[:, :-1]),
            corr_rgb=corr(residual[:, :, 0], residual[:, :, 2]),
            extrema=peak.mean(),
            chroma_detail=np.abs(residual[:, :, 0] - residual[:, :, 2]).mean() / (0.1 + np.abs(hp).mean()),
            pixel_step=step / 255,
            grain=entropy(np.bincount(np.rint(hp).astype(np.int16).ravel() + 256)),
            peak=np.mean(lap > 80),
        )
    else:
        tiles = cv2.resize(edges.astype(np.float32), (12, 12), interpolation=cv2.INTER_AREA)
        rolls = np.arange(12) / 12 + 1 / 24 - 0.5
        z = tiles.sum() + 1e-7
        mass_y, mass_x = tiles.sum(axis=1), tiles.sum(axis=0)
        vals = tiles.ravel()
        gini = ((2 * np.arange(1, len(vals) + 1) - len(vals) - 1) * np.sort(vals)).sum() / (len(vals) * z)
        components = cv2.connectedComponentsWithStats(edges.astype(np.uint8), connectivity=8)[2][1:]
        keep = components[
            (components[:, 2] >= 2)
            & (components[:, 2] <= 34)
            & (components[:, 3] >= 3)
            & (components[:, 3] <= 40)
        ]
        sizes = keep[:, 3] if len(keep) else np.zeros(1)
        rows = np.bincount(keep[:, 1], minlength=h)
        d.update(
            self_similarity=1 - np.abs(gy - gy[:, ::-1]).mean() / 255,
            sym_vertical=1 - np.abs(gy - gy[::-1]).mean() / 255,
            edge_spread=tiles.std(),
            edge_gini=gini,
            empty_tiles=(tiles < 0.012).mean(),
            center_mass=tiles[3:9, 3:9].sum() / z,
            periphery=1 - tiles[1:11, 1:11].sum() / z,
            axis_offset=np.hypot(np.dot(mass_x, rolls), np.dot(mass_y, rolls)) / z,
            row_cv=mass_y.std() / (mass_y.mean() + 0.005),
            col_cv=mass_x.std() / (mass_x.mean() + 0.005),
            busy_tiles=(tiles > 0.25).mean(),
            tone_spread=cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA).std() / 255,
            n_shapes=len(keep) * 1e4 / (h * w),
            shape_size=np.median(sizes),
            shape_height_cv=sizes.std() / (sizes.mean() + 0.01),
            ink_rows=np.mean(rows > 0),
            shape_rhythm=(rows**2).sum() / max(1, rows.sum() ** 2),
            quiet_border=min(tiles[:, 0].mean(), tiles[:, -1].mean(), tiles[0].mean(), tiles[-1].mean()),
            shape_range=np.percentile(sizes, 90) / max(1, np.median(sizes)),
        )
    values = {k: round(float(v), 7) for k, v in d.items()}
    if audit is not None:
        from .image_trace import capture

        extras = (
            (hp, flat, residual, peak, delta_h, delta_v, step)
            if photo
            else (tiles, sizes, rows, keep, mass_x, mass_y, rolls)
        )
        audit.update(
            capture(
                domain,
                original,
                values,
                gray=gray,
                chroma=chroma,
                bright=bright,
                colors=colors,
                lap=lap,
                mag=mag,
                edges=edges,
                mask=mask,
                diag=diag,
                gy=gy,
                energy=energy,
                a=a,
                b=b,
                radius=radius,
                extras=extras,
            )
        )
    return values
