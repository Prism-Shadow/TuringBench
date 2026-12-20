"""Film sequences from numerical annotations only. Never open a movie or evaluate a spreadsheet macro."""

from __future__ import annotations

import csv
import io
import itertools
import zipfile
from collections import Counter

import numpy as np

from .catalog import DATA, save_json, sha256
from .common import RAW, uid, write

ROOT = DATA / "cinema"
SOURCE = RAW / "cinema"
BATCHES = ("scale", "distance", "duration")
FPS = (24, 25, 30, 23.976, 29.97)
LENGTH = 8


def pack(runs):
    """Nonoverlapping windows without ever bridging a discontinuity."""
    data = []
    n = 0
    for run in runs:
        n += len(run)
        for i in range(0, len(run) - LENGTH + 1, LENGTH):
            data.append("".join(str(x) for x in run[i : i + LENGTH]))
    return data, n


def annotations(raw):
    lines = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(lines) != ["", "time", "shotscale"]:
        raise ValueError("Unexpected scale header")
    for row, clock, label in lines:
        hour, minute, second = map(int, clock.split(":"))
        if not (0 <= minute < 60 and 0 <= second < 60 and int(label) in range(10)):
            raise ValueError("Invalid time or scale code")
        yield int(row), hour * 3600 + minute * 60 + second, int(label)


def scales(rows, extended=True):
    group = []
    prev = None
    for row, t, value in rows:
        if prev and prev != (row, t):
            if group:
                yield group
            group = []
        prev = row + 1, t + 1
        if value == 9 or (not extended and value in (0, 8)):
            if group:
                yield group
            group = []
        elif not group or group[-1] != value:
            group.append(value)
    if group:
        yield group


def scale_inputs(path):
    stats = Counter()
    missing = Counter()
    batches = {key: [] for key in BATCHES[:2]}
    with zipfile.ZipFile(path) as z:
        catalogue = next(n for n in z.namelist() if n.endswith("/list.csv"))
        titles = csv.DictReader(io.StringIO(z.read(catalogue).decode("utf-8-sig")), delimiter=";")
        for x in titles:
            missing[x["director"].lower(), int(x["Year"])] += 1
            stats["listed"] += 1
        found = set()
        for name in sorted(z.namelist()):
            if not name.endswith(".csv") or name == catalogue:
                continue
            director, file = name.split("/")[-2:]
            year = int(file[:4])
            if year >= 2022:
                raise ValueError("Not pre-2022")
            fold = director.lower()
            missing[fold, year] -= 1
            stats["files"] += 1
            rows = list(annotations(z.read(name)))
            if not rows:
                stats["empty"] += 1
                continue
            key = uid("cinema", "scale", file)
            original = bytes(r[2] for r in rows)
            if original in found:
                raise ValueError("Duplicate film annotations")
            found.add(original)
            stats["rows"] += len(rows)
            stats["only_unavailable"] += int(original.count(9) == len(rows))
            stats["unavailable"] += original.count(9)
            stats["foreground_or_insert"] += original.count(8) + original.count(0)
            stats["interruptions"] += sum(
                p + 1 != q or i + 1 != j for (i, p, _), (j, q, _) in zip(rows, rows[1:])
            )
            for keyset in batches:
                blocks, total = pack(scales(rows, extended=keyset == "scale"))
                stats[keyset + "_runs"] += total
                if not blocks:
                    stats[keyset + "_no_blocks"] += 1
                if blocks:
                    batches[keyset].append(dict(film=key, fold=fold, year=year, blocks=blocks))
    if any(n < 0 for n in missing.values()):
        raise ValueError("Director and year not found in catalogue")
    return batches, dict(stats=stats, absent=[list(k) for k in missing.elements()])


def alignment(data):
    """Choose columns by frame/second consistency. Missing or invalid pairs create hard boundaries."""
    matrix = np.array(
        [[v if type(v) in (int, float) else np.nan for v in row[:6]] for row in data], dtype=float
    )
    if matrix.ndim != 2 or len(matrix) < 2:
        raise ValueError("Missing cut information")
    best = None
    for frame in range(min(4, matrix.shape[1])):
        delta = np.diff(matrix[:, frame])
        if not np.any(delta >= 0.5):
            continue
        for duration in range(matrix.shape[1]):
            if duration == frame:
                continue
            for offset in (0, 1):
                seconds = matrix[offset : offset + len(delta), duration]
                valid = (delta >= 0.5) & (seconds > 0) & (seconds < 600)
                if not np.any(valid):
                    continue
                for rate in FPS:
                    fit = valid & (np.abs(delta - seconds * rate) < 0.45)
                    n = int(fit.sum())
                    if best and n <= best[0]["ok"]:
                        continue
                    best = (
                        dict(frame=frame, seconds=duration, offset=offset, fps=rate, ok=n, pairs=len(delta)),
                        np.where(fit, np.floor(delta + 0.5), 0).astype(int),
                    )
    if not best:
        raise ValueError("No candidate column pair")
    return best


def quintiles(values):
    ordered = sorted(v for v in values if v > 0)
    if not ordered:
        raise ValueError("No valid durations")
    n = len(ordered)
    mapping = {}
    smaller = 0
    for value, count in sorted(Counter(ordered).items()):
        mapping[value] = ((2 * smaller + count) * 5) // (2 * n)
        smaller += count
    for ok, group in itertools.groupby(values, key=bool):
        if ok:
            yield [mapping[v] for v in group]


def duration_inputs(path):
    from python_calamine import CalamineWorkbook

    data = []
    checks = []
    distinct = set()
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if "/Movies1915to2015/" not in name or not name.endswith((".xls", ".xlsx")):
                continue
            year, file = name.split("/")[-2:]
            if not 1915 <= int(year) <= 2015:
                raise ValueError("Unexpected release year")
            book = CalamineWorkbook.from_filelike(io.BytesIO(z.read(name)))
            rows = book.get_sheet_by_index(0).to_python()
            check, intervals = alignment(rows)
            case = uid("cinema", "duration", year, file)
            checks.append(dict(**check, film=case, year=int(year)))
            if check["ok"] / check["pairs"] < 0.95:
                continue
            blocks, kept = pack(quintiles(intervals))
            if not blocks or kept != check["ok"]:
                raise ValueError("Incorrect number of durations")
            if tuple(blocks) in distinct:
                raise ValueError("Duplicate timing sequence")
            distinct.add(tuple(blocks))
            data.append(dict(film=case, fold=year, year=int(year), blocks=blocks))
    return data, checks


def main():
    a = SOURCE / "scales.zip"
    b = SOURCE / "durations.zip"
    batches, scale = scale_inputs(a)
    batches["duration"], checks = duration_inputs(b)
    index = dict(scales=sha256(a), durations=sha256(b), counts={}, scale=scale, workbooks=checks)
    for tag, films in batches.items():
        path = ROOT / (tag + ".jsonl.gz")
        write(path, sorted(films, key=lambda x: x["film"]))
        index["counts"][tag] = dict(
            films=len(films),
            folds=len({x["fold"] for x in films}),
            blocks=sum(len(x["blocks"]) for x in films),
            sha256=sha256(path),
        )
        print(tag, index["counts"][tag], flush=True)
    save_json(ROOT / "inputs.json", index)


if __name__ == "__main__":
    main()
