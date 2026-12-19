"""Read archived self-vocoding pairs and verify historical source audio without extracting the archive."""

from __future__ import annotations

import hashlib
import re
import struct
import tarfile
import zlib
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .catalog import save_json
from .common import RAW, uid, write

WORK = Path("work/voice")
ARCHIVE = RAW / "lsv"
ORIGINAL = RAW / "libritts/train-clean-100.tar.gz"
LENGTH = 45046253997
MASTER_DIGEST = "bee5261df62de16ef900861358afae08"
ORIGIN_DIGEST = "4a8c202b78fe1bc0c47916a98f3a2ea8"
SYSTEMS = ("diffwave", "gt", "melgan", "parallel_wave_gan", "wavegrad", "wavenet", "wavernn")
MODELS = tuple(m for m in SYSTEMS if m != "gt")
HISTORY = WORK / "source.jsonl.gz"
INFO = WORK / "archive.json"


class Tail(BytesIO):
    """Expose the absolute offsets expected by ZIP64 in a central-directory-only read."""

    def __init__(self, data):
        self.start = LENGTH - len(data)
        super().__init__(data)

    def tell(self):
        return super().tell() + self.start

    def seek(self, offset, whence=0):
        n = offset - self.start if whence == 0 else offset
        return super().seek(n, whence) + self.start


@dataclass(frozen=True)
class Block:
    start: int
    end: int

    def path(self, system):
        return ARCHIVE / f"{system}-{self.start:05}-{self.end:05}.bin"

    def cached(self):
        return WORK / f"{self.start:05}-{self.end:05}.jsonl.gz"


def key(entry):
    return Path(entry.filename).stem.removesuffix("_gen")


def case(name):
    return uid("self-vocoding", name)


def group(name):
    return uid("libritts-reader", name.split("_")[0])


def directory():
    entries = {name: [] for name in SYSTEMS}
    with ZipFile(Tail((ARCHIVE / "index.bin").read_bytes())) as z:
        for e in z.infolist():
            if e.is_dir():
                continue
            _, system, base = e.filename.split("/")
            pattern = r"\d+_\d+_\d{6}_\d{6}" + ("" if system == "gt" else "_gen") + r"\.wav"
            if (
                system not in entries
                or not re.fullmatch(pattern, base)
                or e.flag_bits
                or e.compress_type != 8
                or e.file_size > 4_000_000
                or e.compress_size > 4_000_000
            ):
                raise ValueError("Unexpected audio member")
            entries[system].append(e)
    ref = list(map(key, entries["gt"]))
    if (
        len(ref) != 13201
        or len(set(ref)) != len(ref)
        or any(list(map(key, v)) != ref for v in entries.values())
    ):
        raise ValueError("Unmatched source and resynthesis")
    return entries


def selected(entries):
    ids = [key(e).split("_")[0] for e in entries["gt"]]
    unique = list(dict.fromkeys(ids))
    boundaries = [i for i, k in enumerate(ids) if i == 0 or ids[i - 1] != k]
    if len(unique) != 221 or len(boundaries) != 221:
        raise ValueError("Unexpected speaker groups")
    limits = boundaries[::3] + [len(ids)]
    order = sorted(range(len(limits) - 1), key=lambda i: uid("voice-block", i))
    blocks = []
    for idx in order:
        b = Block(limits[idx], limits[idx + 1])
        if not all(b.path(s).is_file() for s in SYSTEMS):
            break
        blocks.append(b)
    if not blocks:
        raise ValueError("No complete archive blocks")
    return blocks


def verify_download(blocks):
    paths = [block.path(s) for s in SYSTEMS for block in sorted(blocks, key=lambda b: b.start)]
    index = ARCHIVE / "index.bin"
    if set(ARCHIVE.glob("*.bin")) != set([*paths, index]):
        raise ValueError("Unexpected additional archive parts")
    size = sum(p.stat().st_size for p in [*paths, index])
    if len(blocks) == 74:
        md = hashlib.md5()
        for p in [*paths, index]:
            with p.open("rb") as f:
                for blob in iter(lambda: f.read(1 << 20), b""):
                    md.update(blob)
        if size != LENGTH or md.hexdigest() != MASTER_DIGEST:
            raise ValueError("LibriSeVoc ZIP checksum mismatch")
    return dict(blocks=len(blocks), bytes=size, full_archive_checked=len(blocks) == 74)


def fetch(f, offset, entry):
    """Inflate a bounded individual member and verify local name, size and central CRC."""
    f.seek(entry.header_offset - offset)
    h = f.read(30)
    if h[:4] != b"PK\x03\x04" or len(h) != 30:
        raise ValueError("Truncated archive member")
    n, m = struct.unpack("<HH", h[26:])
    if f.read(n) != entry.filename.encode("ascii"):
        raise ValueError("Wrong archive item")
    f.read(m)
    inflater = zlib.decompressobj(-15)
    data = inflater.decompress(f.read(entry.compress_size), entry.file_size + 1)
    if not inflater.eof or len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise ValueError("Bad voice file checksum")
    return data


def base_offset(entries, b, system):
    return 0 if system == SYSTEMS[0] and b.start == 0 else entries[system][b.start].header_offset


def native(source):
    import soundfile as sf

    with sf.SoundFile(BytesIO(source)) as stream:
        if stream.samplerate != 24000 or stream.channels != 1 or stream.frames > 24000 * 60:
            raise ValueError("Unexpected 24 kHz audio properties")
        subtype = stream.subtype
        x = stream.read(dtype="float32")
    if not np.isfinite(x).all() or len(x) < 1200:
        raise ValueError("Invalid speech data")
    return x, subtype


def agreement(archive, original):
    """Separate byte equality, decoded equality and approximate waveform linkage."""
    if archive == original:
        return dict(match="bytes")
    x, _ = native(archive)
    y, _ = native(original)
    if np.array_equal(x, y):
        return dict(match="waveform")
    import math

    from scipy.signal import correlate

    # Whole-wave similarity is only a diagnostic. Publish no audio fingerprints.
    x = x.astype(float)
    y = y.astype(float)
    x -= x.mean()
    y -= y.mean()
    c = correlate(x, y, mode="full", method="fft")
    lag = int(np.argmax(c)) - len(y) + 1
    n = min(len(x) - max(0, lag), len(y) - max(0, -lag))
    a = x[max(0, lag) : max(0, lag) + n]
    b = y[max(0, -lag) : max(0, -lag) + n]
    rho = float(a @ b) / max(1e-12, math.sqrt((a @ a) * (b @ b)))
    category = (
        "close"
        if rho >= 0.995
        and n >= 0.98 * min(len(x), len(y))
        and min(len(x), len(y)) >= 0.9 * max(len(x), len(y))
        else "different"
    )
    return dict(match=category, correlation=round(rho, 7), offset=lag)


def sources(entries, blocks):
    """Stream the independent historical archive once. Never extract its paths to disk."""
    with ORIGINAL.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ORIGIN_DIGEST:
            raise ValueError("LibriTTS MD5 mismatch")
    wanted = {key(entries["gt"][i]): (b, i) for b in blocks for i in range(b.start, b.end)}
    history = {}
    with tarfile.open(ORIGINAL, "r|gz", bufsize=1 << 20) as t:
        for header in t:
            name = Path(header.name).stem
            if not header.name.endswith(".wav") or name not in wanted:
                continue
            if not header.isfile() or header.size > 8_000_000 or case(name) in history:
                raise ValueError("Unexpected historical reference")
            b, i = wanted[name]
            with b.path("gt").open("rb") as f:
                gt = fetch(f, base_offset(entries, b, "gt"), entries["gt"][i])
            with t.extractfile(header) as f:
                history[case(name)] = agreement(gt, f.read())
    for name in wanted:
        history.setdefault(case(name), dict(match="not_found"))
    return history


def check():
    entries = directory()
    blocks = selected(entries)
    meta = verify_download(blocks)
    history = sources(entries, blocks)
    counts = Counter(v["match"] for v in history.values())
    print(len(history), counts, flush=True)
    write(HISTORY, (dict(case=k, **v) for k, v in sorted(history.items())))
    save_json(INFO, dict(**meta, aligned=len(history), origin=counts))


if __name__ == "__main__":
    check()
