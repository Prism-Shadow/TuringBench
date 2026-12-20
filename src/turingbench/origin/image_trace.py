"""Measurement notes and a 12 x 12 grid for local image evidence. Never a generative mask.

The method dictionary can be read in the standard-library replay. Capture needs the same NumPy
and OpenCV arrays as the existing measurement pipeline. None of the diagnostic fields are inputs.
"""

from __future__ import annotations

import math

METHODS = {
    "luma": "将每个像素转成灰度，平均值除以 255。",
    "contrast": "将全图灰度的总体标准差除以 255。",
    "span": "灰度第 95 百分位减去第 5 百分位，再除以 255。",
    "chroma": "转成 HSV，取饱和度通道的均值除以 255。",
    "chroma_sd": "取 HSV 饱和度通道的总体标准差除以 255。",
    "clamp": "灰度低于 5 或高于 250 的像素数除以像素总数。",
    "luma_entropy": "统计 256 级灰度的频率 p，对所有非空档求和 −p log₂(p)。",
    "color_entropy": "红、绿、蓝各分 8 档，统计 512 种组合。对非空档的频率 p 求和 −p log₂(p)。",
    "top_color": "红、绿、蓝各分 8 档。取像素最多的一种组合在全图的占比。",
    "neutral": "取 HSV 饱和度低于 22 的像素占比。",
    "edges": "计算横、纵 Sobel 导数并各除以 4，合成梯度模。梯度模至少为 40 计为强边缘，除以全部像素数。",
    "diagonal": "在强边缘中，横向和纵向梯度的绝对值都大于梯度模 35% 的比例。无强边缘时记 0。",
    "flat": "把梯度模低于 3 的位置计为平坦像素，再计算全图占比。",
    "rough": "使用拉普拉斯算子对灰度求二阶变化，取绝对值后求平均，最后除以 255。",
    "rough_sd": "计算灰度拉普拉斯绝对值的总体标准差，再除以 255。",
    "weak_edges": "用 1 减去强边缘数与梯度模至少为 8 的像素数之比。分母至少为 1，全平图按此定义取 1。",
    "freq_hi": "对灰度图作离散余弦变换，去掉直流分量。取归一化频率半径平方至少为 0.45 的能量占比。",
    "freq_mid": "取灰度离散余弦变换中归一化频率半径平方从 0.06 到 0.45 之间的能量占比，含下界，不含上界。",
    "freq_axis": "灰度离散余弦变换去掉直流分量后，取横向或纵向频率为零的能量占比。",
    "seam8": "分别在每隔 8 像素的横、竖网格和全图求相邻亮度差的均值。两值各加 0.25，再用网格值除以全图值。",
    "seam2": "分别在每隔 2 像素的横、竖网格和全图求相邻亮度差的均值。两值各加 0.25，再用网格值除以全图值。",
    "smooth_resid": "减去 3×3 高斯平滑图，在梯度模低于 10 的区域取灰度残差绝对值的均值，除以 255。无该类像素时为 0。",
    "corr_luma": "计算高斯平滑后的灰度残差。比较同一行左右相邻残差，取去均值后的线性相关。",
    "corr_rgb": "分别计算红色和蓝色通道的高斯平滑残差，再取两者之间去均值后的线性相关。",
    "extrema": "将每点灰度和上下左右四个邻点比较，严格高于全部邻点或低于全部邻点的比例。边界只看画内邻点。",
    "chroma_detail": "用红蓝通道高斯残差之差的绝对值均值，除以灰度残差绝对值均值加 0.1。",
    "pixel_step": "分别沿水平方向和垂直方向计算相邻亮度差绝对值的均值，两方向各占一半，再除以 255。",
    "grain": "高斯平滑灰度残差取整后分档。对每档正频率 p 求和 −p log₂(p)。",
    "peak": "统计灰度拉普拉斯绝对值大于 80 的像素占比。",
    "self_similarity": "频谱计算所用的小灰度图与其左右镜像逐点作差，1 减去平均绝对差除以 255 的结果。",
    "sym_vertical": "频谱计算所用的小灰度图与其上下镜像逐点作差，1 减去平均绝对差除以 255 的结果。",
    "edge_spread": "把强边缘占比汇入 12×12 网格，再对 144 个数计算总体标准差。",
    "edge_gini": "按强边缘占比将网格从低到高排序。以 2 倍名次减 145 为权重求和，除以 144 倍网格值总和，分母含防零项。",
    "empty_tiles": "12×12 网格中，强边缘占比低于 1.2% 的格数除以 144。",
    "center_mass": "第 4 至 9 行、第 4 至 9 列交叉区域中的强边缘密度总和，除以 144 格密度之和。",
    "periphery": "用 1 减去中间 10×10 格强边缘密度总和在全网格中的占比。完全没有边缘时按此规则得到 1。",
    "axis_offset": "将画面宽和高各视作 1，用每格强边缘密度作权重，取重心到画面中心的欧氏距离。",
    "row_cv": "把强边缘密度逐行求和。用 12 个行和的总体标准差除以行和均值加 0.005。",
    "col_cv": "把强边缘密度逐列求和。用 12 个列和的总体标准差除以列和均值加 0.005。",
    "busy_tiles": "12×12 网格中，强边缘占比高于 25% 的格数除以 144。",
    "tone_spread": "把灰度图按面积汇入 12×12 网格。取 144 个灰度均值的总体标准差除以 255。",
    "n_shapes": "取强边缘的八邻域连通区域，保留限定尺寸的小轮廓，计算每万像素的个数。",
    "shape_size": "取小轮廓高度的中位数。单位是测量图的像素，没有这类轮廓时记 0。",
    "shape_height_cv": "用小轮廓高度的总体标准差除以均值加 0.01。",
    "ink_rows": "取至少有一个小轮廓顶边开始的行数，除以图高。",
    "shape_rhythm": "逐行统计顶边落在该行的小轮廓数。用各行数量的平方和除以总数的平方，分母至少为 1。",
    "quiet_border": "在 12×12 网格四条最外侧边上分别计算强边缘密度的均值，取最小者。",
    "shape_range": "用小轮廓高度第 90 百分位除以高度中位数，分母至少为 1。",
}
COMPRESSION = {
    "seam2",
    "seam8",
    "smooth_resid",
    "corr_luma",
    "corr_rgb",
    "chroma_detail",
    "grain",
    "extrema",
    "pixel_step",
    "peak",
    "rough",
    "rough_sd",
}
SHAPES = {"n_shapes", "shape_size", "shape_height_cv", "ink_rows", "shape_rhythm", "shape_range"}
COLOR = {
    "luma",
    "contrast",
    "span",
    "clamp",
    "chroma",
    "chroma_sd",
    "luma_entropy",
    "color_entropy",
    "neutral",
    "top_color",
}
FREQUENCY = {"freq_axis", "freq_hi", "freq_mid"}
NO_MASK = "颜色表示亮度或强边缘比例。不能由此确定某个区域是否经过生成、修补或人工修改。"


def qualification(key):
    if key in COMPRESSION:
        return "压缩、截图、缩放、降噪或相机锐化也会改变这个读数。"
    if key in SHAPES:
        return "按测量图宽 2 至 34、高 3 至 40 像素筛选轮廓。图标、线条和插图也可能被计入，无法当作字数。"
    if key in COLOR:
        return "曝光、色彩处理、留白和背景选择都可能造成这种差异。"
    if key in FREQUENCY:
        return "灰度图先按每边不超过 128 像素缩放，必要时去掉末行或末列使边长为偶数。频率按矩阵高、宽分别归一化。重复纹理、插画和存储方式也会产生不同频谱。"
    return "边缘与构图受画幅、图文密度及缩放影响。不能仅凭此值判断画面质量。"


def pack(plane, gray, edges, numbers):
    import cv2

    e = cv2.resize(edges.astype("float32"), (12, 12), interpolation=cv2.INTER_AREA)
    l = cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA)
    if set(numbers) != set(plane["values"]):
        raise ValueError("Missing image evidence details")
    points = {}
    for k, value in plane["values"].items():
        if k not in METHODS or not math.isfinite(value):
            raise ValueError("Unexpected image metric")
        points[k] = dict(
            key=k, value=value, calculation=METHODS[k], details=numbers[k], qualification=qualification(k)
        )
    height, width = gray.shape
    h, w = plane["original"]
    domain = plane["domain"]
    if domain in ("photo", "photo-32"):
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        frame = [left, top, left + side, top + side]
        part = (
            f"取中央方形，横向第 {left + 1} 至 {left + side} 列，纵向第 {top + 1} 至 {top + side} 行。"
            if w != h
            else "使用整个方形画面。"
        )
    else:
        frame = [0, 0, w, h]
        part = "使用整幅画面，长边缩放到 448 像素。"
    visual = dict(
        domain=domain,
        source=[w, h],
        window=frame,
        measured=[width, height],
        description=f"解码后为 {w}×{h} 像素。{part}统计表按 {width}×{height} 像素计算。",
        edges=[round(min(1.0, max(0.0, float(v))), 7) for v in e.ravel()],
        tone=[round(min(1.0, max(0.0, float(v) / 255)), 7) for v in l.ravel()],
        grid_width=12,
        note=NO_MASK,
    )
    return dict(visual=visual, terms=points)


def attach(analysis, diagnostics):
    if not diagnostics:
        return
    if analysis["domain"] != diagnostics["visual"]["domain"]:
        raise ValueError("Wrong image evidence cohort")
    selected = analysis["evidence"]
    if analysis["engine"] == "counts":
        entries = list(selected.values())
    else:
        entries = [q for v in selected.values() for q in v]
    for v in entries:
        t = diagnostics["terms"][v["key"]]
        if not math.isclose(t["value"], v["value"], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Image trace does not match the selected feature")
        v["image_measure"] = t
    analysis["visual"] = diagnostics["visual"]


def capture(
    domain,
    original,
    values,
    *,
    gray,
    chroma,
    bright,
    colors,
    lap,
    mag,
    edges,
    mask,
    diag,
    gy,
    energy,
    a,
    b,
    radius,
    extras,
):
    import numpy as np

    hi = int(edges.sum())
    total = edges.size
    low, high = np.percentile(gray, [5, 95])

    def fraction(test, base=total):
        return f"本图为 {int(test.sum()):,} / {base:,}。"

    def counts(v):
        return f"{len(v)} 档中有 {int(np.count_nonzero(v))} 档非空，最大一档有 {int(v.max()):,} 个像素。"

    def spectrum(test):
        return f"变换矩阵宽 {gy.shape[1]}、高 {gy.shape[0]}。所选频带共 {int(test.sum())} 个位置，归一化能量为 {float(energy[test].sum()):.6g}。"

    data = dict(
        luma=f"灰度均值 {float(gray.mean()):.5g}，共 {total:,} 个像素。",
        contrast=f"灰度标准差 {float(gray.std()):.5g}。",
        span=f"本图为 ({high:.5g} − {low:.5g}) ÷ 255。",
        chroma=f"饱和度均值 {float(chroma.mean()):.5g}。",
        chroma_sd=f"饱和度标准差 {float(chroma.std()):.5g}。",
        clamp=fraction((gray < 5) | (gray > 250)),
        luma_entropy=counts(bright),
        color_entropy=counts(colors),
        top_color=f"本图为 {int(colors.max()):,} / {total:,}。",
        neutral=fraction(chroma < 22),
        edges=fraction(edges),
        diagonal=fraction(edges & diag, hi) if hi else "没有强边缘。",
        flat=fraction(mag < 3),
        rough=f"灰度二阶变化绝对值均值 {float(lap.mean()):.5g}。",
        rough_sd=f"灰度二阶变化绝对值的标准差 {float(lap.std()):.5g}。",
        weak_edges=f"强边缘有 {hi:,} 个像素，梯度模至少为 8 的有 {int(mask.sum()):,} 个。",
        freq_hi=spectrum(radius >= 0.45),
        freq_mid=spectrum((radius >= 0.06) & (radius < 0.45)),
        freq_axis=spectrum((a == 0) | (b == 0)),
    )
    if domain in ("photo", "photo-32"):
        hp, flat, residual, peak, delta_h, delta_v, step = extras

        def seam(k):
            x = delta_h[:, k - 1 :: k].mean()
            y = delta_v[k - 1 :: k].mean()
            return f"网格边界上两方向均值为 {float(x):.5g} 和 {float(y):.5g}，全图两方向合计均值为 {float(step):.5g}。"

        data.update(
            seam8=seam(8),
            seam2=seam(2),
            smooth_resid=f"平缓位置共 {int(flat.sum()):,} 个，残差绝对值之和为 {float((np.abs(hp) * flat).sum()):.6g}。",
            corr_luma=f"共 {gray.shape[0] * (gray.shape[1] - 1):,} 对相邻位置。相关计算在方差乘积中加 10⁻⁶ 后开方作分母。",
            corr_rgb=f"共 {total:,} 对同一位置的残差。相关计算在方差乘积中加 10⁻⁶ 后开方作分母。",
            extrema=fraction(peak),
            peak=fraction(lap > 80),
            chroma_detail=f"本图为 {float(np.abs(residual[:, :, 0] - residual[:, :, 2]).mean()):.5g} ÷ ({float(np.abs(hp).mean()):.5g} + 0.1)。",
            pixel_step=f"两方向均值为 {float(delta_h.mean()):.5g} 和 {float(delta_v.mean()):.5g}。",
            grain=f"取整后出现 {len(np.unique(np.rint(hp)))} 个不同的残差值。",
        )
    else:
        tiles, sizes, rows, keep, mass_x, mass_y, rolls = extras
        z = tiles.sum() + 1e-7
        pairs = gy.size

        def axes(mass):
            return f"平均值 {float(mass.mean()):.5g}，总体标准差 {float(mass.std()):.5g}。"

        def mirror(v):
            return f"缩至 {gy.shape[1]}×{gy.shape[0]} 后共 {pairs:,} 对位置，平均绝对差为 {float(np.abs(gy - v).mean()):.5g}。"

        borders = [float(x.mean()) for x in (tiles[0], tiles[-1], tiles[:, 0], tiles[:, -1])]
        data.update(
            self_similarity=mirror(gy[:, ::-1]),
            sym_vertical=mirror(gy[::-1]),
            edge_spread=axes(tiles),
            edge_gini=f"网格密度之和 {float(tiles.sum()):.6g}。求分母前先对该和加 10⁻⁷。",
            empty_tiles=fraction(tiles < 0.012, 144),
            busy_tiles=fraction(tiles > 0.25, 144),
            center_mass=f"中央 36 格密度和 {float(tiles[3:9, 3:9].sum()):.6g}，全网格密度和加 10⁻⁷ 为 {float(z):.6g}。",
            periphery=f"内部 100 格密度和 {float(tiles[1:11, 1:11].sum()):.6g}，全网格密度和加 10⁻⁷ 为 {float(z):.6g}。",
            axis_offset=f"横向偏移 {float(np.dot(mass_x, rolls) / z):+.5g}，纵向偏移 {float(np.dot(mass_y, rolls) / z):+.5g}。右方和下方为正。",
            col_cv=axes(mass_x),
            row_cv=axes(mass_y),
            tone_spread=f"按网格聚合后的标准差为 {float(values['tone_spread']) * 255:.5g}。",
            n_shapes=f"共 {len(keep):,} 个轮廓，{total:,} 个像素。",
            shape_size=f"共 {len(keep):,} 个轮廓，中位数 {float(np.median(sizes)):.5g}。",
            shape_height_cv=f"共 {len(keep):,} 个轮廓。" + axes(sizes),
            ink_rows=fraction(rows > 0, len(rows)),
            shape_rhythm=f"各行数量平方和 {int((rows**2).sum()):,}，轮廓数量 {len(keep):,}。",
            quiet_border="上、下、左、右四边分别为 " + "、".join(f"{x:.3%}" for x in borders) + "。",
            shape_range=f"共 {len(keep)} 个小轮廓，高度第 90 百分位为 {float(np.percentile(sizes, 90)):.5g}，中位数 {float(np.median(sizes)):.5g}。",
        )
    return pack(dict(values=values, domain=domain, original=original), gray, edges, data)
