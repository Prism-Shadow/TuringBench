"""Read a comparable 80-unit window in six additional English genres. No benchmark answers in the prompt."""

from __future__ import annotations

import re
from collections import Counter

from . import writing
from .catalog import DATA, RESULTS, load_json, sha256, vector
from .common import read, split_for
from .genres_history import BREAKS

VERSION = "genres-80-v1"
LABELS = dict(
    books="书籍梗概",
    news="英语新闻",
    poetry="英语诗歌",
    recipes="食谱做法",
    reddit="英语论坛帖",
    reviews="电影评论",
)
HOME = DATA / "genres"
OUT = RESULTS / "genres"
N = 80
REFERENCE = ("gpt2", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat")
EXTRA = ("chatgpt", "cohere", "cohere-chat", "gpt3", "gpt4")
SYSTEMS = REFERENCE + EXTRA
CONFIGS = tuple(
    (m, decode, penalty)
    for m in SYSTEMS
    for decode in ("greedy", "sampling")
    for penalty in (("no", "yes") if m in REFERENCE else ("no",))
)
COLS = sorted(writing.TEXT_NAMES)
PRIMARY = tuple(i for i, c in enumerate(CONFIGS) if c[0] in REFERENCE)
WORDS = re.compile(r"^[A-Za-z]")
STATS = ("word_repeat4", "unique", "singletons")


def field(genre):
    if genre not in LABELS:
        raise ValueError("Unknown supplemental genre")
    return LABELS[genre]


def window(text, genre):
    """Preserve case and punctuation inside the window; avoid using surrounding punctuation or total length."""
    field(genre)
    clean = writing.clean(BREAKS.sub(" ", text))
    tokens = list(writing.TOKEN.finditer(clean))
    if len(tokens) < N:
        raise ValueError("short")
    selected = tokens[-N:] if genre == "recipes" else tokens[:N]
    if sum(bool(WORDS.match(t.group())) for t in selected) < 50:
        raise ValueError("language")
    result = clean[selected[0].start() : selected[-1].end()]
    if len(result) > 20_000:
        raise ValueError("long")
    if (
        len(writing.TOKEN.findall(result.lower())) != N
        or len(writing.TOKEN.findall(writing.clean(result).lower())) != N
    ):
        # Lowercasing certain Unicode letters may introduce ASCII letters, and trimming
        # a prefix can complete a numeric/HTML expression. Never silently change the budget.
        raise ValueError("unstable_window")
    return result, len(tokens)


def features(text):
    values = writing.features(text)
    if values["units"] != N:
        raise ValueError("Changed window")
    return vector(COLS, values)


def archive(genre):
    field(genre)
    return HOME / (genre + ".jsonl.gz")


def index(genre):
    field(genre)
    return HOME / (genre + ".json")


def schema(genre):
    return dict(columns=COLS, description=writing.TEXT_NAMES, label=field(genre), domain=genre)


def checked(genre):
    meta = load_json(index(genre))
    if (
        meta["domain"] != genre
        or meta["version"] != VERSION
        or meta["columns"] != COLS
        or meta["configurations"] != [list(entry) for entry in CONFIGS]
        or sha256(archive(genre)) != meta["data"]
    ):
        raise ValueError("Different panel")
    seen = set()
    counts = Counter()
    sizes = [0] * len(CONFIGS)
    paired = Counter()
    units = COLS.index("units")
    for row in read(archive(genre)):
        c = row["case"]
        if (
            set(row) != {"case", "group", "split", "human", "ai", "primary", "year", "archives"}
            or c in seen
            or row["split"] != split_for(row["group"])
            or not 1800 <= row["year"] < 2022
            or not row["archives"]
        ):
            raise ValueError("Invalid historical comparison")
        seen.add(c)
        selected = row["primary"]
        if len(row["ai"]) != len(CONFIGS) or (
            selected is not None and (selected not in PRIMARY or not row["ai"][selected])
        ):
            raise ValueError("Invalid reference choice")
        if (selected is None) != all(not row["ai"][i] for i in PRIMARY):
            raise ValueError("Unexpected paired denominator")
        counts[row["split"]] += 1
        if selected is not None:
            paired[row["split"]] += 1
        for i, q in enumerate([*row["ai"], row["human"]]):
            if q is None and i < len(CONFIGS):
                continue
            if len(q) != len(COLS) or q[units] != N:
                raise ValueError("Malformed features")
            if i < len(CONFIGS):
                sizes[i] += 1
        yield row
    if counts != meta["counts"] or paired != meta["paired"] or sizes != meta["available"]:
        raise ValueError("Unexpected panel sizes")


def matrix(genre):
    for r in checked(genre):
        if r["primary"] is not None:
            yield dict(
                case=r["case"],
                group=r["group"],
                split=r["split"],
                year=r["year"],
                lang="en",
                x=[r["human"], r["ai"][r["primary"]]],
            )
