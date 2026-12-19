"""ASVspoof 2019 LA. Verify archived trials and audio bytes before selecting paired controls."""

from __future__ import annotations

import math
import multiprocessing as mp
import struct
import zlib
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .common import RAW, rng, row, summarize, uid, write

SPEECH_NAMES = {
    "seconds": "时长（秒）",
    "silent": "低于峰值 40 分贝的短帧比例",
    "noise_floor": "短帧能量十分位数（相对分贝）",
    "energy_range": "短帧能量分位跨度（分贝）",
    "energy_step": "相邻短帧音量差（分贝）",
    "energy_jump": "相邻短帧音量差超过 10 分贝的比例",
    "zcr": "活跃帧过零率",
    "zcr_sd": "活跃帧过零率标准差",
    "periodic": "短时延迟相关峰值均值",
    "periodic_sd": "短时延迟相关峰值标准差",
    "centroid": "平均频谱重心（赫兹）",
    "centroid_sd": "频谱重心波动（赫兹）",
    "flatness": "平均频谱平坦度",
    "entropy_freq": "归一化频谱熵",
    "entropy_sd": "频谱熵标准差",
    "flux": "归一频谱变化均值",
    "flux_sd": "归一频谱变化标准差",
    "peak_share": "最强频点能量份额",
    "rolloff": "累计能量九成处频率（赫兹）",
    "clipped_sample": "接近满量程采样点比例",
    "exact_zero": "精确零值采样点比例",
    "silent_runs": "每秒低音量区段数",
    "active_fraction": "高于峰值负 25 分贝的帧比例",
    "spectral_low": "低于 125 赫兹的能量比例",
    "spectral_mid": "1–2 千赫兹的能量比例",
    "spectral_high": "4–6 千赫兹的能量比例",
    "spectral_top": "6 千赫兹以上能量比例",
}
RATE = 16000


def load_audio(source):
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(BytesIO(source) if isinstance(source, bytes) else source) as f:
        if not 1000 <= f.samplerate <= 192000 or f.channels > 8:
            raise ValueError("Unsupported sampling rate or channel count")
        x = f.read(min(len(f), f.samplerate * 30), dtype="float32", always_2d=True).mean(axis=1)
        if f.samplerate != RATE:
            g = math.gcd(f.samplerate, RATE)
            x = resample_poly(x, RATE // g, f.samplerate // g)
    return x


def narrow(x):
    from scipy.signal import resample_poly

    return resample_poly(resample_poly(x, 1, 2), 2, 1)


def features(x, *, trace=False):
    """Aggregate 25 ms windows spaced by 10 ms. This does not identify individual speakers."""
    from scipy.fft import irfft, rfft

    if len(x) < RATE // 4 or np.max(np.abs(x)) <= 1e-6 or not np.isfinite(x).all():
        raise ValueError("Too little non-silent audio")
    frame = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    y = frame - frame.mean(axis=1, keepdims=True)
    energy = 10 * np.log10((y * y).mean(axis=1) + 1e-12)
    db = np.maximum(-90, energy - energy.max())
    active = db > -40
    change = np.abs(np.diff(db))
    selected = y[active]
    crossing = np.mean(np.signbit(selected[:, 1:]) != np.signbit(selected[:, :-1]), axis=1)
    power = np.abs(rfft(selected * np.hanning(400).astype(np.float32), 512)) ** 2 + 1e-12
    norm = power / power.sum(axis=1, keepdims=True)
    f = np.fft.rfftfreq(512, 1 / RATE)
    centroid = (norm * f).sum(axis=1)
    entropy = -(norm * np.log(norm)).sum(axis=1) / math.log(len(f))
    flux = np.abs(np.diff(norm, axis=0)).sum(axis=1) / 2 if len(norm) > 1 else np.zeros(1)
    flatness = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)
    rolloff = f[np.argmax(norm.cumsum(axis=1) >= 0.90, axis=1)]
    ac = irfft(np.abs(rfft(selected, 1024)) ** 2, 1024, axis=1)
    periodic = ac[:, 32:240].max(axis=1) / (ac[:, 0] + 1e-8)
    q10, q90 = np.percentile(db, [10, 90])
    mean_spec = norm.mean(axis=0)
    d = dict(
        seconds=len(x) / RATE,
        silent=np.mean(~active),
        noise_floor=q10,
        energy_range=q90 - q10,
        energy_step=change.mean(),
        energy_jump=np.mean(change > 10),
        zcr=crossing.mean(),
        zcr_sd=crossing.std(),
        periodic=periodic.mean(),
        periodic_sd=periodic.std(),
        centroid=centroid.mean(),
        centroid_sd=centroid.std(),
        flatness=flatness.mean(),
        entropy_freq=entropy.mean(),
        entropy_sd=entropy.std(),
        flux=flux.mean(),
        flux_sd=flux.std(),
        peak_share=np.max(norm, axis=1).mean(),
        rolloff=rolloff.mean(),
        clipped_sample=np.mean(np.abs(x) >= 0.999),
        exact_zero=np.mean(x == 0),
        silent_runs=(int(not active[0]) + np.sum(active[:-1] & ~active[1:])) * RATE / len(x),
        active_fraction=np.mean(db > -25),
        spectral_low=mean_spec[f < 125].sum(),
        spectral_mid=mean_spec[(f >= 1000) & (f < 2000)].sum(),
        spectral_high=mean_spec[(f >= 4000) & (f < 6000)].sum(),
        spectral_top=mean_spec[f >= 6000].sum(),
    )
    values = {k: round(float(v), 10) for k, v in d.items()}
    if trace:
        from .media_trace import sound

        return sound(
            values,
            rate=RATE,
            x=x,
            db=db,
            active=active,
            change=change,
            crossing=crossing,
            periodic=periodic,
            centroid=centroid,
            flatness=flatness,
            entropy=entropy,
            flux=flux,
            norm=norm,
            rolloff=rolloff,
            mean_spec=mean_spec,
            f=f,
        )
    return values


class ArchiveDirectory(BytesIO):
    """A byte-range view of the official LA.zip central directory (no media copied from it)."""

    start = 7627949105

    def tell(self):
        return super().tell() + self.start

    def seek(self, offset, whence=0):
        return super().seek(offset - (self.start if whence == 0 else 0), whence) + self.start


def trials():
    with ZipFile(ArchiveDirectory((RAW / "la.central").read_bytes())) as archive:
        checks = {Path(t.filename).name: (t.CRC, t.file_size) for t in archive.infolist()}
    truth = {}
    for subset in ("train.trn", "dev.trl", "eval.trl"):
        name = f"ASVspoof2019.LA.cm.{subset}.txt"
        raw = (RAW / (name + ".deflate")).read_bytes()
        offset = 30 + sum(struct.unpack("<HH", raw[26:30]))
        content = zlib.decompress(raw[offset:], -15)
        if (zlib.crc32(content), len(content)) != checks[name]:
            raise ValueError("Protocol checksum mismatch")
        for line in content.decode().splitlines():
            speaker, file, _, system, label = line.split()
            truth[file] = (subset[:3], speaker, system, label)
    return truth, checks


def recordings():
    import pyarrow.parquet as pq

    files = sorted((RAW / "la").glob("*.parquet")) + sorted((RAW / "voice/data").glob("test-*.parquet"))
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=128):
            for r in batch.to_pylist():
                k = r["audio_file_name"] if "audio_file_name" in r else Path(r["path"]).stem
                yield (
                    k,
                    r["audio"]["bytes"],
                    int(r["key"] if "key" in r else r["label"]),
                    f.relative_to(RAW).as_posix(),
                )


def choose():
    truth, checks = trials()
    seen, by_speaker = set(), defaultdict(lambda: [[], []])
    speakers = defaultdict(set)
    for key, content, label, src in recordings():
        if key in seen or not content.startswith(b"fLaC"):
            raise ValueError("Repeated key or non-FLAC file")
        if (zlib.crc32(content), len(content)) != checks[key + ".flac"]:
            raise ValueError("Mirror checksum mismatch: " + key)
        seen.add(key)
        stage, spk, system, answer = truth[key]
        if (answer != "bonafide") != bool(label):
            raise ValueError("Protocol mismatch: " + key)
        # FLAC STREAMINFO allows duration matching before decoding any waveform.
        value = int.from_bytes(content[18:26], "big")
        if value >> 44 != RATE:
            raise ValueError("Unexpected sample rate")
        n = value & ((1 << 36) - 1)
        speakers[stage].add(spk)
        by_speaker[stage, spk][label].append((key, n, system, src))
    if seen != set(truth) or len(set.union(*speakers.values())) != sum(map(len, speakers.values())):
        raise ValueError("Speaker leakage or missing recordings")
    print("checked", len(seen), {k: len(v) for k, v in speakers.items()}, flush=True)
    tuning = sorted(speakers["dev"])
    rng("la-dev").shuffle(tuning)
    for (stage, spk), (humans, models) in sorted(by_speaker.items()):
        split = {"tra": "train", "dev": "dev" if spk in tuning[:8] else "cal", "eva": "test"}[stage]
        rnd = rng("la-pairs", spk)
        rnd.shuffle(humans)
        rnd.shuffle(models)
        # Same nominal speaker, closest unused duration. Text and speaking intent need not be the same.
        for k, n, _, source in humans:
            if not models:
                break
            j = min(range(len(models)), key=lambda i: abs(models[i][1] - n))
            fake, length, system, afile = models.pop(j)
            yield row(
                "speech",
                source,
                uid(k, fake),
                "la:" + spk,
                k,
                year=2019,
                lang="en",
                split=split,
                ai=fake,
                model=system,
                ai_source=afile,
                precomputed=True,
                duration_gap=abs(length - n) / RATE,
                matched=False,
            )


def process(batch):
    replies = []
    for k, contents, test in batch:
        x = load_audio(contents)
        try:
            replies.append((k, features(x), features(narrow(x)) if test else None))
        except ValueError:
            replies.append((k, None, None))
    return replies


def build(workers):
    pairs = list(choose())
    print(
        "pairs",
        len(pairs),
        "ms gap",
        np.percentile([p["duration_gap"] * 1000 for p in pairs], [50, 90, 99]),
        Counter(p["model"] for p in pairs),
        flush=True,
    )
    selected = {p[k]: p["split"] == "test" for p in pairs for k in ("human", "ai")}

    def batches():
        batch = []
        for k, data, _, _ in recordings():
            if k not in selected:
                continue
            batch.append((k, data, selected[k]))
            if len(batch) == 32:
                yield batch
                batch = []
        if batch:
            yield batch

    values = {}
    with mp.Pool(workers) as pool:
        for result in pool.imap_unordered(process, batches()):
            for k, x, alt in result:
                values[k] = x, alt
            if len(values) % 2048 == 0:
                print("measured", len(values), flush=True)
    keep = []
    for r in pairs:
        a, b = values[r["human"]], values[r["ai"]]
        if a[0] is None or b[0] is None:
            continue
        r.update(human=a[0], ai=b[0])
        if r["split"] == "test":
            r.update(narrow_human=a[1], narrow_ai=b[1])
        keep.append(r)
    summarize(keep)
    write("work/speech.jsonl.gz", keep)


def full_test(workers):
    """A separate stress test on the original mixture, including real-only speakers."""
    truth, checks = trials()

    def blocks():
        buf = []
        for key, data, label, _ in recordings():
            stage, _, _, actual = truth[key]
            if stage != "eva":
                continue
            if (zlib.crc32(data), len(data)) != checks[key + ".flac"] or (actual != "bonafide") != bool(
                label
            ):
                raise ValueError("Archive verification failed")
            buf.append((key, data, False))
            if len(buf) == 32:
                yield buf
                buf = []
        if buf:
            yield buf

    def export(pool):
        counts = Counter()
        for batch in pool.imap(process, blocks()):
            for key, data, _ in batch:
                _, speaker, model, label = truth[key]
                if data is None:
                    counts["invalid"] += 1
                    continue
                counts[label] += 1
                yield dict(
                    case=uid("la-eval", key),
                    group=uid("group", "la:" + speaker),
                    model=model,
                    y=int(label == "spoof"),
                    x=data,
                )
        print(counts)

    with mp.Pool(workers) as pool:
        write("work/speech-full.jsonl.gz", export(pool))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--complete-test", action="store_true")
    if parser.parse_args().complete_test:
        full_test(5)
    else:
        build(5)
