"""Separate film and polarity word counts from unrelated historical reviews, never shown to the detector."""

from __future__ import annotations

import hashlib
import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict

from . import movie_archive as h
from .catalog import load_json, save_json, sha256
from .common import read, uid, write

RATING = re.compile(
    r"(?:[一二三四五六七八九十两零〇半\d]+(?:[.点]\d+)?(?:颗|个)?(?:星|分(?!钟|钱|之))(?:半)?|[★☆⭐🌟]+)"
)
REF = h.WORK / "lexical.jsonl.gz"
REF_META = h.HOME / "reference.json"
WINDOW = 64
RESERVOIR = 4000
PER_SIDE = 800
THRESHOLD = 5
SHRINK = 600


def mask(titles):
    if not titles or "" in titles:
        raise ValueError("Missing film titles")
    return re.compile("|".join(map(re.escape, sorted(titles, key=lambda t: (-len(t), t)))))


def normalize(text):
    return h.trim(unicodedata.normalize("NFKC", text))


def redact(text, pattern):
    return h.han(RATING.sub("", pattern.sub("", normalize(text))))


def shingles(text, k):
    return [text[i : i + k] for i in range(len(text) - k + 1)]


def terms(text):
    return set(shingles(text, 2) + shingles(text, 3))


def surface(text, pattern, target):
    compact = normalize(text)
    length = len(h.trim(text))
    return dict(
        title=bool(pattern.search(compact)),
        rating=bool(RATING.search(compact)),
        first="我" in text,
        characters=length,
        off=abs(length - target) * 5 > target if target else None,
    )


def sample_priority(s):
    # Avoid depending on source order or Python's randomized hash.
    return -int.from_bytes(hashlib.blake2b(s.encode(), digest_size=12, person=b"cine-1").digest(), "big")


def select():
    meta = h.ready()
    if sha256(h.DMSC) != meta["archives"][h.DMSC.name]:
        raise ValueError("Modified reference input")
    human = h.sourced("human")
    films = {r["film_title"]: uid("cine-film", r["film_title"]) for r in human.values()}
    pattern = mask(films)
    excluded = {r["local_name"] for r in read(h.UNUSED)}
    first = {redact(r["text"], pattern)[: h.MIN_HAN] for r in human.values()}
    for r in read(h.SAMPLE):
        first.add(redact(r["text"], pattern)[: h.MIN_HAN])
    buckets = defaultdict(list)
    reasons = Counter()
    for name, owner, when, collected, stars, original in h.archive():
        if (
            name not in films
            or not owner.strip()
            or stars not in ("1", "2", "4", "5")
            or len(original) < h.MIN_HAN
            or not h.dated(when, collected)
        ):
            reasons["metadata_rating_or_short"] += 1
            continue
        person = h.user(owner)
        if person in excluded:
            reasons["evaluation_owner"] += 1
            continue
        text = redact(original, pattern)[:WINDOW]
        if len(text) < h.MIN_HAN or text[: h.MIN_HAN] in first:
            reasons["short_or_same_start"] += 1
            continue
        if not h.eligible(original):
            reasons["screen"] += 1
            continue
        key = films[name], int(int(stars) > 3)
        score = sample_priority(person + "\t" + text + "\t" + films[name])
        v = (score, person, text, when[:4])
        q = buckets[key]
        if len(q) < RESERVOIR:
            heapq.heappush(q, v)
        elif q[0] < v:
            heapq.heapreplace(q, v)
        reasons["candidate"] += 1
    all_buckets = sorted(((v, key) for key, rows in buckets.items() for v in rows), reverse=True)
    final = defaultdict(list)
    used_text = set()
    seen = set()
    for (_, person, text, year), key in all_buckets:
        if text in used_text or person in seen or len(final[key]) >= PER_SIDE:
            continue
        if text[: h.MIN_HAN] in first or person in excluded:
            raise ValueError("Test contributor or opening leaked")
        used_text.add(text)
        seen.add(person)
        final[key].append(dict(group=key[0], side=key[1], year=int(year), text=text))
    caps = {f: min(len(final[f, 0]), len(final[f, 1])) for f in sorted(films.values())}
    if not caps or min(caps.values()) <= 0:
        raise ValueError("Missing class or movie")
    result = [r for f, n in caps.items() for side in (0, 1) for r in final[f, side][:n]]
    write(REF, result)
    save_json(
        REF_META,
        dict(
            selection=sha256(h.META),
            sha256=sha256(REF),
            per_side=caps,
            n=len(result),
            years=Counter(r["year"] for r in result),
            excluded=reasons,
        ),
    )
    print(
        "historical",
        len(result),
        "movies",
        len(caps),
        "minimum of either class",
        min(caps.values()),
        flush=True,
    )


def checked():
    check = load_json(REF_META)
    if check["selection"] != sha256(h.META) or check["sha256"] != sha256(REF):
        raise ValueError("Changed review word sample")
    samples = list(read(REF))
    grouped = Counter((r["group"], r["side"]) for r in samples)
    if len(samples) != check["n"] or len({r["text"] for r in samples}) != check["n"]:
        raise ValueError("Duplicate historical opinions")
    if any(not h.MIN_HAN <= len(r["text"]) <= WINDOW or r["year"] >= 2022 for r in samples):
        raise ValueError("Bad review sample")
    if grouped != {(g, k): n for g, n in check["per_side"].items() for k in (0, 1)}:
        raise ValueError("Unbalanced classes")
    return samples


class Words:
    """Binary document frequencies. Film and attitude use separate thresholds and reference sets."""

    def __init__(self, archive):
        self.films = sorted({r["group"] for r in archive})
        self.index = {g: i for i, g in enumerate(self.films)}
        self.documents = len(archive)
        self.size = Counter(r["group"] for r in archive)
        counts = Counter((r["group"], r["side"]) for r in archive)
        if len(self.films) < 2 or any(counts[g, 0] != counts[g, 1] or not counts[g, 1] for g in self.films):
            raise ValueError("Both polarities are required in equal proportions per film")
        # First pass retains only terms common enough to influence either score.
        full = Counter(t for r in archive for t in terms(r["text"]))
        by = {t: Counter() for t, n in full.items() if n >= THRESHOLD}
        del full
        for r in archive:
            pos = 2 * self.index[r["group"]] + r["side"]
            for term in terms(r["text"]):
                if term in by:
                    by[term][pos] += 1
        self.rates = {}
        for term, c in by.items():
            k = sum(c.values())
            p = k / self.documents
            weights = [
                math.log((c[2 * i] + c[2 * i + 1] + SHRINK * p) / ((self.size[g] + SHRINK) * p))
                for i, g in enumerate(self.films)
            ]
            high = sum(n for i, n in c.items() if i % 2)
            self.rates[term] = (weights, k - high, high, c)

    def evaluate(self, actual, text):
        own = self.index[actual]
        scores = [0.0] * len(self.films)
        support = 0
        polarity = 0.0
        signed = 0
        for term in sorted(terms(text)):
            if term not in self.rates:
                continue
            w, low, high, c = self.rates[term]
            support += 1
            for i, t in enumerate(w):
                scores[i] += t
            lo, hi = low - c[2 * own], high - c[2 * own + 1]
            if lo + hi >= THRESHOLD:
                polarity += math.log((hi + 2) / (lo + 2))
                signed += 1
        peak = max(scores)
        ties = scores.count(peak)
        return dict(
            hit=int(scores[own] == peak) / ties,
            movie_terms=support,
            attitude=polarity,
            other_terms=signed,
            ties=ties,
        )

    @classmethod
    def load(cls):
        return cls(checked())


if __name__ == "__main__":
    select()
