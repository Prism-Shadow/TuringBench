"""Pin two music archives, verify the duplicate pitch grid and parse only literal listener totals."""

from __future__ import annotations

import bz2
import csv
import hashlib
import io
import pickletools
import re
import struct
import tarfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .catalog import save_json, sha256
from .chorale_score import excerpt, kern_score, midi_score
from .common import RAW, RELEASE, read, write

BASE = RELEASE / "music"
PANEL = ("bach", "ks", "extension", "coco")
ARCHIVES = {
    "sapp-2021.zip": "158fd37e0b3446fcfa75823ea3bd401a777baec4fc54860e317608b518c6b32f",
    "js-fakes-2021.zip": "54ac975f0a52ccf48bf1360a34eda343cab278e0237fc1e41d81f07b4b065c9a",
    "js-fakes-2024.zip": "718bf628d0ce2223ec65518987b34965045831e38b79959945d1e430b5250951",
    "coco/checks.md5": "8c5250c7f27bd8bb948f4226285e5ba2731cb15762866b38d3b7b61a7064e35d",
}
N_FILES = (370, 500, 700, 24000)
VOTES = [(1081, 633), (1351, 748), (732, 409), (366, 225), (348, 223), (170, 83), (4048, 2321)]


def member(archive, path):
    matches = [n for n in archive.namelist() if n.endswith("/" + path)]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous member")
    return archive.read(matches[0])


def scores(panel):
    return BASE / (panel + ".jsonl.gz")


def records():
    for panel in PANEL:
        yield from read(scores(panel))


def row(panel, key, voices, **kwargs):
    result = dict(id=f"{panel}-{key}", panel=panel, **kwargs)
    if voices is None:
        return result | dict(excluded="meter")
    selection = excerpt(voices)
    result["steps"] = len(voices[0])
    if selection is None:
        return result | dict(excluded="short" if len(voices[0]) < 96 else "rest")
    return result | dict(start=selection[0], satb=selection[1])


def history():
    with ZipFile(RAW / "sapp-2021.zip") as archive:
        for path in sorted(archive.namelist()):
            if path.endswith(".krn"):
                key = re.fullmatch(r"chor(\d{3})\.krn", Path(path).name)[1]
                yield row("bach", key, kern_score(archive.read(path).decode("utf8")))


def votes(blob):
    """Inspect float bytes in the exact pinned file. Never execute a pickle or resolve globals."""
    names = []
    values = []
    for op, arg, _ in pickletools.genops(blob):
        if op.name == "SHORT_BINUNICODE":
            names.append(arg)
        if op.name == "SHORT_BINBYTES":
            values.append(struct.unpack("<d", arg)[0])
    fields = [
        "skill_0",
        "responses",
        "numpy.core.multiarray",
        "scalar",
        "numpy",
        "dtype",
        "f8",
        "<",
        "correct",
        "ave_plays",
        "ave_time",
        *[f"skill_{i}" for i in range(1, 6)],
        "total",
    ]
    keys = [f"midi/{i}.mid" for i in range(500)]
    if names != [keys[0], *fields, *keys[1:]] or len(values) != 14000:
        raise ValueError("Different JSF metadata layout")
    all_rows = []
    for i in range(500):
        counts = []
        for k in range(7):
            n = 28 * i + 4 * k
            total, correct = values[n : n + 2]
            if not (total.is_integer() and correct.is_integer() and 0 <= correct <= total):
                raise ValueError("Invalid votes")
            counts.append([int(total), int(correct)])
        if [sum(t) for t in zip(*counts[:6], strict=True)] != counts[-1]:
            raise ValueError("Vote strata mismatch")
        all_rows.append(counts)
    for level, expected in enumerate(VOTES):
        if tuple(sum(t) for t in zip(*(x[level] for x in all_rows), strict=True)) != expected:
            raise ValueError("Vote counts differ from table 2")
    return all_rows


def verify_grids(blob):
    """Read the literal little-endian arrays, never call numpy.load with object support."""
    with ZipFile(io.BytesIO(blob)) as npz:
        data = npz.read("pitches.npy")
    if not data.startswith(b"\x93NUMPY\x01\x00v\x00") or not data[127:128] == b"\n":
        raise ValueError("Unexpected pitch array")
    buffers = [value for op, value, _ in pickletools.genops(data[128:]) if op.name == "BINBYTES"]
    if len(buffers) != 500:
        raise ValueError("Missing JSF pitch grids")
    return buffers


def ks_chorus():
    with ZipFile(RAW / "js-fakes-2021.zip") as early, ZipFile(RAW / "js-fakes-2024.zip") as all_js:
        path = "metadata/js-fakes-dataset.pkl"
        blob = member(all_js, path)
        if member(early, path) != blob:
            raise ValueError("Changed vote record")
        vote_rows = votes(blob)
        grids = verify_grids(member(all_js, "js-fakes-16thSeparated.npz"))
        for panel, directory, size in [("ks", "midi", 500), ("extension", "jsf-extended", 700)]:
            for i in range(size):
                path = f"{directory}/{i}.mid"
                midi = member(all_js, path)
                if (panel == "ks" or i < 50) and midi != member(early, path):
                    raise ValueError("Changed early music")
                voices = midi_score(midi)
                info = {}
                if panel == "ks":
                    encoded = b"".join(
                        struct.pack("<4d", *(z or -1 for z in x)) for x in zip(*voices, strict=True)
                    )
                    if grids[i] != encoded:
                        raise ValueError("MIDI disagrees with the published array")
                    info["votes"] = vote_rows[i]
                yield row(panel, f"{i:03d}", voices, **info)


def archive_files(kind, index, hashes):
    path = RAW / "coco" / f"{kind}-{index}.tar.bz2"
    # The publisher's checksum is also verified against our pinned SHA-256 source inventory.
    if sha256(path) != hashes[path.name]:
        raise ValueError("Corrupt CocoChorales shard")
    with bz2.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            if not entry.name.startswith("./") or entry.size > 200000:
                raise ValueError("Unexpected record")
            yield entry.name[2:], archive.extractfile(entry).read().decode("utf8")


def coco_voice(text, bpm):
    reader = csv.reader(io.StringIO(text))
    if next(reader)[-4:] != ["pitch", "onset", "offset", "note_length"]:
        raise ValueError("Unexpected expression fields")
    notes = []
    residual = 0
    for line in reader:
        pitch, onset, offset, length = map(int, line[-4:])
        if not 0 <= pitch <= 127 or onset < 0 or length < 0 or offset - onset != length:
            raise ValueError("Invalid note expression")
        if not pitch:
            continue
        # Frames last 4 ms. 60,000 / (4 * 4) = 3750. Round positive half ties up.
        slot = (onset * bpm + 1875) // 3750
        residual = max(residual, abs(onset * bpm - slot * 3750))
        notes.append((slot, pitch))
    if not notes:
        return None, residual, "empty"
    if notes[0][0] != 0 or notes[-1][0] >= 128:
        return None, residual, "boundary"
    voice = []
    for n, (slot, pitch) in enumerate(notes):
        end = notes[n + 1][0] if n + 1 < len(notes) else 128
        if end <= slot:
            return None, residual, "onset"
        voice.extend([pitch] * (end - slot))
    return voice, residual, None


def shard(index, hashes):
    tempo = {}
    for name, text in archive_files("metadata", index, hashes):
        key = name.removesuffix(".yaml")
        midi = re.search(r"^midi_file: (\d+)\.mid$", text, re.M)[1]
        bpm = int(re.search(r"^tempo: (\d+)$", text, re.M)[1])
        section = re.search(r"^ensemble: (\w+)$", text, re.M)[1]
        if not (50 <= bpm <= 150 and key.startswith(section + "_track") and key not in tempo):
            raise ValueError("Ambiguous tempo record")
        tempo[key] = (midi, bpm, section)
    if len(tempo) != 2000:
        raise ValueError("Incomplete tempo metadata")
    groups = {key: {} for key in tempo}
    for path, text in archive_files("note_expression", index, hashes):
        key, part = path.split("/")
        voice = int(part.split("_", 1)[0])
        if voice not in range(4) or voice in groups[key]:
            raise ValueError("Invalid or repeated part")
        groups[key][voice] = coco_voice(text, tempo[key][1])
    for key, parts in sorted(groups.items()):
        midi, bpm, section = tempo[key]
        info = dict(shard=index, track=key, bpm=bpm, section=section)
        if len(parts) != 4:
            yield dict(id=f"coco-{midi}", panel="coco", excluded="voice", **info)
            continue
        voices, errors, failures = zip(*(parts[i] for i in range(4)), strict=True)
        info["max_error_3750"] = max(errors)
        if any(failures):
            reason = next(x for x in failures if x)
            yield dict(id=f"coco-{midi}", panel="coco", excluded=reason, **info)
            continue
        yield row("coco", midi, voices, **info)


def coco():
    checks = {
        line.split()[1][2:]: line.split()[0]
        for line in (RAW / "coco/checks.md5").read_text().splitlines()
        if len(line.split()) == 2
    }
    hashes = {
        Path(r["name"]).name: r["sha256"]
        for r in read(RELEASE / "sources/files.jsonl.gz")
        if r["study"] == "chorale" and r["name"].startswith("coco/")
    }
    ids = set()
    for index in range(1, 13):
        for kind in ("metadata", "note_expression"):
            with (RAW / "coco" / f"{kind}-{index}.tar.bz2").open("rb") as src:
                if hashlib.file_digest(src, "md5").hexdigest() != checks[f"{kind}/test/{index}.tar.bz2"]:
                    raise ValueError("Publisher checksum mismatch")
        for sample in shard(index, hashes):
            if sample["id"] in ids:
                raise ValueError("Duplicate MIDI")
            ids.add(sample["id"])
            yield sample
        print("CocoChorales", index, len(ids), flush=True)


def extract():
    for name, digest in ARCHIVES.items():
        if sha256(RAW / name) != digest:
            raise ValueError("Wrong score archive")
    write(scores("bach"), history())
    offered = list(ks_chorus())
    for p in PANEL[1:3]:
        write(scores(p), [r for r in offered if r["panel"] == p])
    write(scores("coco"), coco())
    info = {}
    for panel, n in zip(PANEL, N_FILES, strict=True):
        totals = Counter()
        unique = set()
        for r in read(scores(panel)):
            totals[r.get("excluded", "retained")] += 1
            unique.add(r["id"])
        if len(unique) != n or sum(totals.values()) != n:
            raise ValueError("Incomplete panel")
        info[panel] = dict(total=n, **totals)
    save_json(BASE / "coverage.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    extract()
