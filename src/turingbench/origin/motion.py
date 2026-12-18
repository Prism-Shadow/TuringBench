"""Describe visible cuts and approximate audio continuity, without extracting speech or identities."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

FPS = 6
RATE = 12000
HEIGHT, WIDTH = 72, 128
MOTION_NAMES = {
    "light_cut": "相邻镜头平均亮度差",
    "light_cut_sd": "转场亮度差的标准差",
    "flash": "相邻平均亮度差超过 24% 的比例",
    "palette_cut": "相邻镜头的颜色分布距离",
    "palette_cut_max": "最大的颜色分布距离",
    "sketch_cut": "相邻构图缩略图的平均像素差",
    "sketch_sd": "构图像素差的标准差",
    "sketch_max": "最大的构图像素差",
    "detail_cut": "相邻镜头的细节密度差",
    "contrast_cut": "相邻画面对比度差",
    "center_jump": "边缘重心平均位移",
    "center_jump_max": "边缘重心最大位移",
    "return_rate": "隔一格更相似的转场比例",
    "side_flip": "重心在中心线两侧交替的比例",
    "texture_flip": "细节密度变化反向的比例",
    "tone_flip": "亮度变化反向的比例",
    "early_late": "前后半段的亮度差",
    "peak_at": "最大构图变化的相对位置",
    "edge_vs_mid": "首尾转场与其余转场的构图变化差",
    "spacing": "中位镜头时长（秒）",
    "speed_jump": "相邻镜头时长的绝对对数比",
    "duration_cv": "镜头时长变异系数",
    "duration_flip": "镜头时长变化反向的比例",
    "audio_step": "转场平均音量差（分贝）",
    "audio_max": "最大转场音量差（分贝）",
    "loud_jump": "转场音量差超过 12 分贝的比例",
    "motion_change": "邻近镜头运动量差",
    "tail_head": "转场前后边界帧构图差",
    "tail_head_sd": "边界帧构图差的波动",
    "audio_present": "存在可分析的音轨",
}


def media(path, duration=420):
    """Decode only the requested local clip. Ignore subtitles and network inputs."""
    import imageio_ffmpeg

    source = Path(path).resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in (
        ".mp4",
        ".avi",
        ".mov",
        ".m4v",
        ".webm",
        ".gif",
        ".mkv",
        ".mpg",
        ".mpeg",
    ):
        raise ValueError("Unsupported local video")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(source),
        "-t",
        str(duration),
        "-sn",
        "-dn",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    video = subprocess.run(
        cmd
        + [
            "-an",
            "-vf",
            f"fps={FPS},scale={WIDTH}:{HEIGHT}",
            "-threads",
            "1",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        timeout=260,
        creationflags=flags,
    )
    if video.returncode or len(video.stdout) < WIDTH * HEIGHT * 3 * 4:
        raise ValueError("No decodable video frames")
    frames = np.frombuffer(video.stdout, dtype=np.uint8).reshape((-1, HEIGHT, WIDTH, 3))
    audio = subprocess.run(
        cmd + ["-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        capture_output=True,
        timeout=100,
        creationflags=flags,
    )
    sound = np.frombuffer(audio.stdout, dtype="<i2").astype(np.float32) / 32768
    width = RATE // FPS
    n = min(len(frames), len(sound) // width)
    db = None
    if n > 2 and np.max(np.abs(sound)) > 1e-5:
        stream = sound[: n * width].reshape(n, width)
        db = np.clip(10 * np.log10((stream**2).mean(axis=1) + 1e-8), -65, 0)
        db = np.pad(db, (0, len(frames) - n), mode="edge")
    return frames, db


def lowdim(frames):
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    # Both artificial and natural sequences are evaluated on these same frame measurements.
    small = np.stack([cv2.resize(f, (16, 9), interpolation=cv2.INTER_AREA) for f in gray])
    tiny = small.astype(np.float32) / 255
    hist = np.stack(
        [cv2.calcHist([f], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel() for f in frames]
    ).astype(np.float32) / (WIDTH * HEIGHT)
    edges = (
        np.stack(
            [cv2.resize(cv2.Canny(frame, 40, 110), (16, 9), interpolation=cv2.INTER_AREA) for frame in gray]
        ).astype(np.float32)
        / 255
    )
    diff = np.abs(np.diff(gray.astype(np.int16), axis=0)).mean(axis=(1, 2)) / 255.0
    delta = (
        0.6 * diff
        + 0.2 * np.abs(np.diff(hist, axis=0)).sum(axis=1)
        + 0.2 * np.abs(np.diff(edges, axis=0)).mean(axis=(1, 2))
    )
    return tiny.reshape((len(tiny), -1)), hist, edges, delta


def boundaries(delta, board):
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks

    floor = 0.019 if board else 0.060
    baseline = median_filter(delta, size=17, mode="nearest")
    peaks, _ = find_peaks(
        delta,
        distance=3 if board else 4,
        height=np.maximum(floor, baseline * 1.65 + floor * 0.28),
        prominence=floor * 0.33,
    )
    cuts = [int(i) + 1 for i in peaks if i >= 1 and i <= len(delta) - 3]
    return [0, *cuts, len(delta) + 1]


def describe(frames, db, board, explicit=False):
    """Each detected interval supplies a representative panel and two boundary frames."""
    tiny, hist, edges, delta = lowdim(frames)
    boundaries_v = list(range(len(frames) + 1)) if explicit else boundaries(delta, board)
    result = []
    for a, b in zip(boundaries_v, boundaries_v[1:]):
        i = (a + b - 1) // 2
        sal = edges[i]
        mass = float(sal.sum())
        if mass > 0:
            center = [
                float(sal.sum(axis=0) @ (np.arange(16) + 0.5) / 16 / mass),
                float(sal.sum(axis=1) @ (np.arange(9) + 0.5) / 9 / mass),
            ]
        else:
            center = [0.5, 0.5]
        info = dict(
            panel=tiny[i].round(4).tolist(),
            color=hist[i].round(4).tolist(),
            center=center,
            detail=float(sal.mean()),
            start=a,
            end=b,
        )
        if not board:
            info.update(
                head=tiny[a].round(4).tolist(),
                tail=tiny[b - 1].round(4).tolist(),
                motion=float(delta[a : b - 1].mean()) if a + 1 < b else 0.0,
                db_in=float(db[a]) if db is not None else None,
                db_out=float(db[b - 1]) if db is not None else None,
            )
        result.append(info)
    return result


def panels(images):
    from .pixels import decode_rgb

    scaled = [cv2.resize(decode_rgb(f), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for f in images]
    if len(scaled) < 6:
        raise ValueError("At least six ordered storyboard panels are needed")
    return describe(np.stack(scaled), None, True, explicit=True)


def pair_matrix(segments, board):
    # Axis names and order are part of the stored feature definition. No source index in the model.
    def attr(key):
        return np.array([r[key] for r in segments], float)

    def distance(values):
        return np.abs(values[:, None] - values)

    def gap(v):
        return distance(v).mean(axis=-1)

    shape, palette, center = attr("panel"), attr("color"), attr("center")
    bright, contrast = shape.mean(axis=1), shape.std(axis=1)
    diff = [
        distance(bright),
        distance(contrast),
        gap(shape),
        distance(palette).sum(axis=-1) * 0.5,
        np.linalg.norm(distance(center), axis=-1),
        distance(attr("detail")),
        bright[:, None] - bright,
        attr("detail")[:, None] - attr("detail"),
        center[:, 0, None] - center[:, 0],
    ]
    if not board:
        length = np.array([(s["end"] - s["start"]) / FPS for s in segments])
        jump = np.abs(attr("db_out")[:, None] - attr("db_in"))
        diff += [
            gap2(attr("tail"), attr("head")),
            distance(np.log(length)),
            np.nan_to_num(jump),
            distance(attr("motion")),
            np.log(length[:, None] / length),
        ]
    return np.stack(diff, axis=-1)


def gap2(lhs, rhs):
    return np.abs(lhs[:, None] - rhs).mean(axis=2)


def features(segments, board, *, trace=False):
    if len(segments) < 6:
        raise ValueError("At least six shots or panels are needed")
    mat = pair_matrix(segments, board)
    n = len(segments)
    xi = np.arange(n - 1)
    d = mat[xi, xi + 1].T
    light, contrast, shape, palette, center, detail = d[:6]

    def flips(signal):
        return np.mean(signal[:-1] * signal[1:] < 0)

    brightness = np.mean([r["panel"] for r in segments], axis=1)
    center_x = np.array([v["center"][0] for v in segments]) - 0.5
    x = dict(
        light_cut=light.mean(),
        light_cut_sd=light.std(),
        flash=np.mean(light > 0.24),
        palette_cut=palette.mean(),
        palette_cut_max=palette.max(),
        sketch_cut=shape.mean(),
        sketch_sd=shape.std(),
        sketch_max=shape.max(),
        detail_cut=detail.mean(),
        contrast_cut=contrast.mean(),
        center_jump=center.mean(),
        center_jump_max=center.max(),
        return_rate=np.mean(mat[xi[:-1], xi[:-1] + 2, 2] < shape[:-1]),
        side_flip=flips(center_x),
        texture_flip=flips(d[7]),
        tone_flip=flips(d[6]),
        early_late=abs(brightness[: n // 2].mean() - brightness[n // 2 :].mean()),
        peak_at=(np.argmax(shape) + 1) / n,
        edge_vs_mid=shape[[0, -1]].mean() - shape[1:-1].mean(),
    )
    if not board:
        lengths = np.array([(s["end"] - s["start"]) / FPS for s in segments])
        seam, speed, jump, motion = d[9:13]
        x.update(
            spacing=np.median(lengths),
            speed_jump=speed.mean(),
            duration_cv=lengths.std() / lengths.mean(),
            duration_flip=flips(np.diff(lengths)),
            audio_step=jump.mean(),
            audio_max=jump.max(),
            loud_jump=np.mean(jump > 12),
            motion_change=motion.mean(),
            tail_head=seam.mean(),
            tail_head_sd=seam.std(),
            audio_present=float(segments[0]["db_in"] is not None),
        )
    values = {k: round(float(v), 7) for k, v in x.items()}
    if trace:
        from .media_trace import motion as inspect_motion

        return inspect_motion(values, segments, board, mat, FPS)
    return values


def windows(segments, limit=10):
    """Non-overlapping sequences, with the final fragment retained only when long enough."""
    for i in range(0, min(len(segments), 8 * limit), 8):
        if len(segments[i : i + 8]) >= 6:
            yield segments[i : i + 8]
