"""Four voice scores on a sixteenth-note grid. No synthesizer or MIDI dependencies."""

from __future__ import annotations

import io
import itertools
import re
from fractions import Fraction

LENGTH = 96
NAMES = ("parallel", "crossing", "spacing", "leap", "contrary", "change", "range", "together")
INTERVALS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
PAIRS = tuple(itertools.combinations(range(4), 2))


def kern_token(token):
    """Decode only the single-note subset in Sapp's four-column edition."""
    match = re.search(r"(\d+)(\.*)([A-Ga-gr]+)([#n-]*)", token)
    if not match or " " in token:
        raise ValueError("Unsupported notation")
    denom, dots, name, accidentals = match.groups()
    count = (Fraction(32, int(denom)) if int(denom) else Fraction(64)) * (2 - Fraction(1, 2 ** len(dots)))
    if count.denominator != 1 or len(set(name)) != 1:
        raise ValueError("Unsupported pitch or duration")
    if name == "r":
        return 0, int(count)
    octave = 3 + len(name) if name.islower() else 4 - len(name)
    pitch = 12 * (octave + 1) + INTERVALS[name[0].lower()] + accidentals.count("#") - accidentals.count("-")
    if not 0 < pitch < 128:
        raise ValueError("Invalid pitch")
    return pitch, int(count)


def kern_score(text):
    """Read once without repeat expansion. Require synchronized starts and full voice durations."""
    if set(re.findall(r"^\*M(\d+/\d+)", text, re.M)) != {"4/4"}:
        return None
    if "*Ibass\t*Itenor\t*Ialto\t*Isoprn" not in text:
        raise ValueError("Unknown staff order")
    voices = [[], [], [], []]
    for line in text.splitlines():
        if not line or line[0] in "!*=":
            continue
        tick = min(map(len, voices))
        for staff, token in zip(voices, line.split("\t"), strict=True):
            if (token == ".") != (len(staff) > tick):
                raise ValueError("Unaligned kern events")
            if token != ".":
                pitch, count = kern_token(token)
                staff.extend([pitch] * count)
    if len(set(map(len, voices))) != 1:
        raise ValueError("Inconsistent staff lengths")
    return [staff[::2] for staff in reversed(voices)]


def _take(src, n):
    blob = src.read(n)
    if len(blob) != n:
        raise ValueError("Truncated MIDI event")
    return blob


def _uint(src, n):
    return int.from_bytes(_take(src, n), "big")


def _variable(src):
    value = 0
    for _ in range(4):
        part = _uint(src, 1)
        value = (value << 7) | (part & 127)
        if part < 128:
            return value
    raise ValueError("Invalid variable-length integer")


def _track(data, ppq):
    src = io.BytesIO(data)
    tick = 0
    status = None
    track = []
    meter = False
    current = 0
    while True:
        tick += _variable(src)
        op = _uint(src, 1)
        if op == 255:
            meta = _uint(src, 1)
            content = _take(src, _variable(src))
            status = None
            if meta == 0x58:
                if content[:2] != b"\x04\x02":
                    raise ValueError("Only common time 4/4 is supported")
                meter = True
            if meta == 0x2F:
                if content or current or src.read(1):
                    raise ValueError("Unexpected end of track")
                return track, meter
            continue
        if op >= 0xF0:
            raise ValueError("Use a standard file without system events")
        if op < 128:
            if status is None:
                raise ValueError("Missing channel status")
            key = op
        else:
            status = op
            key = _uint(src, 1)
        event = status >> 4
        velocity = 0 if event in (12, 13) else _uint(src, 1)
        if max(key, velocity) > 127:
            raise ValueError("Invalid MIDI data")
        if event not in (8, 9):
            if event == 14 and (velocity, key) != (64, 0):
                raise ValueError("Pitch bends are not supported")
            if event == 11 and key == 64 and velocity >= 64:
                raise ValueError("Sustain pedal is not supported")
            continue
        if status % 16 == 9 or not key:
            raise ValueError("Unsupported percussion or note zero")
        step, remainder = divmod(4 * tick, ppq)
        if remainder or step > 8192:
            raise ValueError("Expected sixteenth grid and at most 512 measures")
        if step == len(track) and current:
            raise ValueError("Empty note")
        track.extend([current] * (step - len(track)))
        if event == 9 and velocity > 0:
            if current:
                raise ValueError("Each voice must be monophonic")
            current = key
        else:
            if current != key:
                raise ValueError("Unmatched note")
            current = 0


def midi_score(data):
    """Restricted SMF1 input, ordered soprano through bass. Track names are never used."""
    stream = io.BytesIO(data)
    if len(data) > 2_000_000 or _take(stream, 10) != b"MThd\x00\x00\x00\x06\x00\x01":
        raise ValueError("Expected type 1 MIDI with a separate track per voice")
    count, ppq = _uint(stream, 2), _uint(stream, 2)
    if not 4 <= count <= 20 or not 0 < ppq < 32768:
        raise ValueError("Invalid MIDI header")
    voices = []
    has_meter = False
    for _ in range(count):
        if _take(stream, 4) != b"MTrk":
            raise ValueError("Missing MIDI track")
        voice, meter = _track(_take(stream, _uint(stream, 4)), ppq)
        if voice:
            voices.append(voice)
        has_meter |= meter
    if stream.read(1) or len(voices) != 4 or not has_meter:
        raise ValueError("Expected four voices and 4/4")
    end = max(map(len, voices))
    return [voice + [0] * (end - len(voice)) for voice in voices]


def excerpt(voices):
    if len(voices) != 4 or len(set(map(len, voices))) != 1:
        raise ValueError("Expected synchronized SATB")
    size = len(voices[0])
    for start in sorted(range(0, size - LENGTH + 1, 4), key=lambda s: (abs(2 * s + LENGTH - size), s)):
        selected = [voice[start : start + LENGTH] for voice in voices]
        if all(min(voice) > 0 for voice in selected):
            return start, selected
    return None


def melody(voice):
    notes = [k for k, _ in itertools.groupby(voice)]
    return tuple(b - a for a, b in itertools.pairwise(notes))


def analyze(voices):
    """Return the numerator/denominator behind each value, and locations of parallel motions."""
    if len(voices) != 4 or any(len(v) != LENGTH or min(v) <= 0 or max(v) > 127 for v in voices):
        raise ValueError("Expected 96 sounding steps for each voice")
    moments = list(zip(*voices, strict=True))
    crossed = sum(a < b or b < c or c < d for a, b, c, d in moments)
    wide = sum(abs(a - b) > 12 or abs(b - c) > 12 for a, b, c, _ in moments)
    both = upper = outer = opposed = leaps = changes = tutti = 0
    flags = []
    for time, (prev, now) in enumerate(itertools.pairwise(moments), 1):
        steps = [b - a for a, b in zip(prev, now, strict=True)]
        if not any(steps):
            continue
        changes += 1
        tutti += int(all(steps))
        for move in steps[:3]:
            if move:
                upper += 1
                leaps += int(abs(move) >= 7)
        if steps[0] and steps[3]:
            outer += 1
            opposed += int(steps[0] * steps[3] < 0)
        for i, j in PAIRS:
            if not steps[i] or not steps[j]:
                continue
            both += 1
            interval = abs(now[i] - now[j]) % 12
            if steps[i] == steps[j] and interval in (0, 7):
                flags.append((time, i, j, interval))
    values = [
        (len(flags), both),
        (crossed, LENGTH),
        (wide, LENGTH),
        (leaps, upper),
        (opposed, outer),
        (changes, LENGTH - 1),
        (max(voices[0]) - min(voices[0]), 1),
        (tutti, changes),
    ]
    return dict(zip(NAMES, values, strict=True)), flags


def vector(counts):
    return [(counts[name][0] / counts[name][1] if counts[name][1] else 0.0) for name in NAMES]
