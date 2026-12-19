"""Calculation notes for observable cuts and audio. Never retain frames, speech or embeddings."""

from __future__ import annotations

from statistics import fmean, median, pstdev

from .measurement import Ledger

CUTS = (
    "只看当前连续 6 至 8 格的顺序，自动分镜可能漏检、错切或受到字幕、闪光影响。不能据此判断镜头内容的作者。"
)
AUDIO = "以 16 kHz 单声道计，25 毫秒一帧，每 10 毫秒取一次。录音链路、静音处理和编码器也会改变读数。"
MOTION = {
    "light_cut": "把代表帧缩成 16×9 灰度图，按 255 归一化。相邻两格的平均灰度相减，取绝对值后求平均。",
    "light_cut_sd": "相邻两格平均灰度的绝对差，取总体标准差。灰度按 255 归一化。",
    "flash": "相邻两格平均灰度的绝对差超过 0.24 的比例。整幅变亮或变暗都计入。",
    "palette_cut": "按 RGB 各 4 档分成 64 种颜色，计算相邻颜色频率绝对差之和的一半，再求平均。",
    "palette_cut_max": "计算相邻两格的 64 档颜色分布距离，取最大值。距离为频率绝对差之和的一半。",
    "sketch_cut": "相邻两格的 16×9 归一化灰度缩图逐像素相减，取绝对值后求平均。",
    "sketch_sd": "相邻两格的 16×9 灰度缩图逐像素求平均绝对差，再取转场之间的总体标准差。",
    "sketch_max": "各相邻对的 16×9 归一化灰度缩图逐像素求平均绝对差，再取最大者。",
    "detail_cut": "代表帧用阈值 40、110 的 Canny 边缘图缩至 16×9。计算相邻格平均边缘密度的绝对差，再取平均。",
    "contrast_cut": "每格计算归一化灰度缩图内灰度的总体标准差，再取相邻格标准差的平均绝对差。",
    "center_jump": "在归一化画幅内计算各格边缘重心。相邻格的重心欧氏距离取平均。无边缘时取中心。",
    "center_jump_max": "相邻格的边缘重心欧氏距离取最大。横、纵坐标均归一化，无边缘时取中心。",
    "return_rate": "每连续三格中，首格和第三格的缩图平均绝对差小于首格和第二格的比例。",
    "side_flip": "相邻格的边缘重心分居竖直中线两侧的比例。重心正好在中线上不计命中。",
    "texture_flip": "连续三格的边缘密度（细节量）先升后降或先降后升的比例。",
    "tone_flip": "连续三格的平均灰度先升后降或先降后升的比例。",
    "early_late": "前半段与后半段的平均灰度差取绝对值。奇数时后半段多一格。",
    "peak_at": "从 1 起计，构图缩图变化最大的首个转场编号除以格数。",
    "edge_vs_mid": "先算首尾两次转场的平均构图变化，再减去其余转场的平均构图变化。",
    "spacing": "以每秒 6 帧换算各镜头时长，再取中位数。单位为秒。",
    "speed_jump": "逐一计算相邻两镜头时长比的自然对数，取绝对值后求平均。",
    "duration_cv": "镜头时长的总体标准差除以平均时长。",
    "duration_flip": "连续三镜头中，时长先升后降或先降后升的比例。",
    "audio_step": "取上个镜头最后一帧与下个镜头第一帧的分贝绝对差，再求平均。没有可用音轨时记 0。",
    "audio_max": "取前一镜头末帧和后一镜头首帧的分贝绝对差的最大值。没有可用音轨时记 0。",
    "loud_jump": "相邻镜头交界处分贝绝对差超过 12 的比例。没有可用音轨时记 0。",
    "motion_change": "镜头内相邻帧的亮度像素差、色频绝对差总和、边缘变化分别乘 0.6、0.2、0.2 再求和。对各镜头均值计算相邻绝对差，再求平均。",
    "tail_head": "取前一镜头的最后一帧和后一镜头的第一帧，计算 16×9 归一化灰度图的像素平均绝对差，再对转场求平均。",
    "tail_head_sd": "取相邻镜头交界两帧灰度缩图的像素平均绝对差，再对转场取总体标准差。",
    "audio_present": "首镜头有可用音量测量记 1。无音轨、过短或接近全静音时可能记 0。",
}
SOUND = {
    "seconds": "用实际读入的采样点数除以每秒 16,000 点，最多分析 30 秒。",
    "silent": "每帧减去帧均值后算能量相对最响帧的分贝数，低至 −40 dB 或以下的帧占比。",
    "noise_floor": "相对最响帧的能量分贝数下限设为 −90 dB，取第 10 百分位。",
    "energy_range": "相对最响帧的分贝数取第 90 百分位减去第 10 百分位，最低按 −90 dB。",
    "energy_step": "相邻帧相对分贝数取差的绝对值，再求平均。",
    "energy_jump": "相邻两帧的分贝绝对差大于 10 的比例。",
    "zcr": "活跃帧逐帧去均值，统计相邻采样点正负号改变的比例，再取平均。",
    "zcr_sd": "逐一计算去均值活跃帧的过零率，取总体标准差。",
    "periodic": "对去均值活跃帧取 32 至 239 个采样点延迟内最大的自相关值，除以零延迟值加 10⁻⁸，再求平均。",
    "periodic_sd": "按延迟 32 至 239 个采样点的归一化自相关峰值，取活跃帧间的总体标准差。",
    "centroid": "每个活跃帧用归一化功率对各频点的赫兹数加权平均，再取帧间均值。",
    "centroid_sd": "逐个活跃帧求归一化功率加权的频率均值，再对帧取总体标准差。",
    "flatness": "每个活跃帧算各频点功率的几何均值与算术均值之比，再取帧间均值。",
    "entropy_freq": "活跃帧内以各频点归一化功率 p 求和 −p ln(p)，除以 ln(257) 后跨帧平均。",
    "entropy_sd": "每个活跃帧计算归一化频谱熵，再对帧取总体标准差。",
    "flux": "在活跃帧序列内，取相邻归一化频谱的绝对差之和的一半，再求平均。仅一帧时取 0。",
    "flux_sd": "对相邻活跃帧间的频谱距离取总体标准差。仅一帧时记 0。",
    "peak_share": "每个活跃帧取能量占比最高的一个频点的份额，再对帧求平均。",
    "rolloff": "活跃帧从低频向高频累加功率，取首次达到 90% 的频率，再求平均。",
    "clipped_sample": "采样点绝对值达到 0.999 或以上的比例。",
    "exact_zero": "数值精确为零的采样点占比。",
    "silent_runs": "在相对能量不高于 −40 dB 的帧中，连续多帧只算一段。段数除以时长。",
    "active_fraction": "相对最响帧能量高于 −25 dB 的帧占比。",
    "spectral_low": "对活跃帧的归一化频谱取平均，求低于 125 Hz 的总份额。",
    "spectral_mid": "对活跃帧的归一化频谱取平均，求 1,000 至 2,000 Hz 的总份额，含下界不含上界。",
    "spectral_high": "对活跃帧的归一化频谱取平均，求 4,000 至 6,000 Hz 的总份额，含下界不含上界。",
    "spectral_top": "对活跃帧的归一化频谱取平均，求不低于 6,000 Hz 的总份额。",
}


def series(xs):
    return "、".join(f"{v:.4g}" for v in xs)


def motion(values, segments, board, mat, fps):
    import numpy as np

    q = Ledger(MOTION, CUTS)
    n = len(segments)
    ordered = np.stack([mat[i, i + 1] for i in range(n - 1)])
    channels = {
        "light_cut": 0,
        "light_cut_sd": 0,
        "palette_cut": 3,
        "palette_cut_max": 3,
        "sketch_cut": 2,
        "sketch_max": 2,
        "sketch_sd": 2,
        "detail_cut": 5,
        "contrast_cut": 1,
        "center_jump": 4,
        "center_jump_max": 4,
    }
    audio = not board and segments[0]["db_in"] is not None
    unavailable = "没有可分析的音轨。零值不能说明转场音量连续。"
    if not board:
        channels.update(
            speed_jump=10, audio_step=11, audio_max=11, motion_change=12, tail_head=9, tail_head_sd=9
        )
    for k, j in channels.items():
        x = ordered[:, j]
        if j == 11 and not audio:
            q.add(k, 0, unavailable)
        else:
            op = "std" if k.endswith("_sd") else ("max" if k.endswith("_max") else "mean")
            q.summary(k, x, operation=op, prefix=f"逐次转场为 {series(x)}。")
    q.fraction("flash", ordered[:, 0] > 0.24)
    q.fraction(
        "return_rate", (mat[i, i + 2, 2] < ordered[i, 2] for i in range(n - 2)), prefix="按三格起点计。"
    )

    def flips(k, x, start=2):
        q.fraction(k, (a * b < 0 for a, b in zip(x, x[1:])), start=start, prefix="按末格计。")

    flips("side_flip", [s["center"][0] - 0.5 for s in segments])
    flips("texture_flip", ordered[:, 7], 3)
    flips("tone_flip", ordered[:, 6], 3)
    light = [fmean(s["panel"]) for s in segments]
    a, b = fmean(light[: n // 2]), fmean(light[n // 2 :])
    q.add("early_late", abs(a - b), f"前 {n // 2} 格平均 {a:.6g}，后 {n - n // 2} 格平均 {b:.6g}。")
    changes = list(ordered[:, 2])
    largest = changes.index(max(changes)) + 1
    q.add("peak_at", largest / n, f"共 {n} 格，最大变化出现在第 {largest} 和 {largest + 1} 格之间。")
    a, b = fmean([changes[0], changes[-1]]), fmean(changes[1:-1])
    q.add("edge_vs_mid", a - b, f"首尾转场均值为 {a:.6g}，其余为 {b:.6g}。")
    if not board:
        length = [(s["end"] - s["start"]) / fps for s in segments]
        q.add("spacing", median(length), f"逐镜时长（秒）为 {series(length)}。")
        q.add(
            "duration_cv",
            pstdev(length) / fmean(length),
            f"共 {n} 个镜头，时长均值 {fmean(length):.6g} 秒，总体标准差 {pstdev(length):.6g} 秒。",
        )
        flips("duration_flip", np.diff(length), 3)
        if not audio:
            q.add("loud_jump", 0, unavailable)
        else:
            q.fraction("loud_jump", ordered[:, 11] > 12, prefix="按转场顺序计。")
        q.add("audio_present", audio, "能读到音量。没有识别声音的内容。" if audio else unavailable)
    return q.finish(values, "storyboard" if board else "finished-video")


def sound(
    values,
    *,
    rate,
    x,
    db,
    active,
    change,
    crossing,
    periodic,
    centroid,
    flatness,
    entropy,
    flux,
    norm,
    rolloff,
    mean_spec,
    f,
):
    import numpy as np

    q = Ledger(SOUND, AUDIO)
    count = int(active.sum())
    stats = f"共 {len(db):,} 帧，高于 −40 dB 的活跃帧有 {count:,} 帧。"
    duration = len(x) / rate
    q.add("seconds", duration, f"有 {len(x):,} 个采样点。")
    for key, hit in (
        ("silent", ~active),
        ("active_fraction", db > -25),
        ("energy_jump", change > 10),
        ("clipped_sample", np.abs(x) >= 0.999),
        ("exact_zero", x == 0),
    ):
        n = int(hit.sum())
        unit = (
            "个采样点"
            if key in ("clipped_sample", "exact_zero")
            else "个帧间变化"
            if key == "energy_jump"
            else "帧"
        )
        q.add(key, n / len(hit), f"计入 {n:,} / {len(hit):,} {unit}。")
    runs = int(not active[0]) + int((active[:-1] & ~active[1:]).sum())
    q.add("silent_runs", runs / duration, f"共 {runs:,} 段，实际读入 {duration:.6g} 秒。")
    lo, hi = np.percentile(db, [10, 90])
    desc = f"共 {len(db):,} 帧。第 10 和第 90 百分位分别为 {lo:.6g}、{hi:.6g} dB。"
    q.add("noise_floor", lo, desc)
    q.add("energy_range", hi - lo, desc)
    frame_spec = "频谱先对 400 点加汉宁窗，用 512 点变换，每帧保留 257 个频点。"
    for key, arr, spread in (
        ("energy_step", change, None),
        ("periodic", periodic, "periodic_sd"),
        ("zcr", crossing, "zcr_sd"),
        ("flatness", flatness, None),
        ("centroid", centroid, "centroid_sd"),
        ("rolloff", rolloff, None),
        ("entropy_freq", entropy, "entropy_sd"),
        ("peak_share", np.max(norm, axis=1), None),
        ("flux", flux, "flux_sd"),
    ):
        avg, sd = float(arr.mean()), float(arr.std())
        message = stats
        if key not in ("periodic", "energy_step", "zcr"):
            message += frame_spec
        if key == "flux" and count == 1:
            message += "缺少相邻帧，按零计。"
        else:
            message += f"参与汇总的 {len(arr):,} 个数均值为 {avg:.6g}，总体标准差 {sd:.6g}。"
        q.add(key, avg, message)
        if spread:
            q.add(spread, sd, message)
    for key, mask in (
        ("spectral_low", f < 125),
        ("spectral_mid", (f >= 1000) & (f < 2000)),
        ("spectral_high", (f >= 4000) & (f < 6000)),
        ("spectral_top", f >= 6000),
    ):
        q.add(key, mean_spec[mask].sum(), stats + frame_spec + f"本频带内有 {int(mask.sum())} 个频点。")
    return q.finish(values, "speech")
