"""Reconstruct the 2021 English→Chinese held-out news experiment, without releasing texts or judges."""

from __future__ import annotations

import csv
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import fmean, pstdev

from . import quality, writing
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import RAW, read, uid, write

SOURCE = RAW / "wmt21/newstest2021.en-zh.all.xml"
RATINGS = RAW / "wmt21/wmt21-regular.20210930.csv"
DIGESTS = {
    "news": "3a8d1efb8e0a7a2847ec236eac5677d8b48523611e702699eee694d1e5cce8ba",
    "ratings": "25b820d2aef1ac711658da9ac15774a264fcc154b24dd901a7cdc7a3c7893b1e",
}
DOMAIN = "localization"
HUMAN = ("translator-A", "translator-B")
N_SYSTEMS = 29
GROUPS = 68
ITEMS = 1002
HOME = DATA / "news-translation"
CASES = HOME / "items.jsonl.gz"
INDEX = HOME / "selection.json"
OUT = RESULTS / "news-translation"
SUMMARY = OUT / "summary.json"
ZEROES = "零〇○"
DIGITS = dict(zip(ZEROES + "一二两三四五六七八九", "0001223456789", strict=True))
TRANS = str.maketrans(DIGITS)
NUMERALS = "".join(DIGITS)
HAN_YEAR = re.compile(rf"(?<![{NUMERALS}\d])([{NUMERALS}]{{4}})(?![{NUMERALS}\d])")
HAN_PERCENT = re.compile(
    rf"百分之\s*([{NUMERALS}十百千]{{1,9}}(?:点[{NUMERALS}]{{1,7}})?)(?![{NUMERALS}十百千万亿点])"
)


def number(value):
    """Conservative common forms, including 十二点五, 九十九 and 一百零三."""
    pure = value.translate(TRANS)
    if not re.fullmatch(r"[0-9十百千]+(?:点[0-9]+)?", pure):
        return None
    whole, _, decimals = pure.partition("点")
    if whole.isascii():
        total = int(whole)
    else:
        total = 0
        prev = 10000
        digit = None
        zero = False
        for i, c in enumerate(whole):
            if c.isdigit():
                if c == "0" and digit is None and i and not zero:
                    zero = True
                    continue
                if c == "0" or digit is not None:
                    return None
                digit = int(c)
            else:
                place = {"十": 10, "百": 100, "千": 1000}[c]
                if place >= prev:
                    return None
                if digit is None:
                    if i or c != "十":
                        return None
                    digit = 1
                total += digit * place
                prev = place
                digit = None
                zero = False
        if digit is not None:
            if prev > 10 and not zero:
                return None
            total += digit
        elif zero:
            return None
    return Decimal(str(total) + ("." + decimals if decimals else ""))


def punctuation(text):
    """A comma following non-numeric prose is not a thousands separator (see ANCHOR_CHECK_PLAN)."""
    return re.sub(r"(?<!\d),(?=\d)", " ", unicodedata.normalize("NFKC", text))


def relaxed(text):
    normalized = unicodedata.normalize("NFKC", text)
    years, per = quality.anchors(normalized)
    for match in HAN_YEAR.findall(normalized):
        yr = int(match.translate(TRANS))
        if 1600 <= yr <= 2099:
            years.add(yr)
    for match in HAN_PERCENT.findall(normalized):
        value = number(match)
        if value is not None:
            per.add(value)
    return years, per


def anchor_counts(expected, observed):
    return {
        k: dict(count=len(a), missed=len(a - b), new=len(b - a))
        for k, a, b in zip(("year", "percent"), expected, observed, strict=True)
    }


def identifier(document, number):
    return uid("news-translation", document, number)


def parse(d):
    key = d.attrib["id"]
    slots = {}
    ids = None
    for version in d:
        if version.tag == "src":
            k = "source"
        elif version.tag == "ref":
            k = "translator-" + version.attrib["translator"]
        elif version.tag == "hyp":
            k = version.attrib["system"]
        else:
            raise ValueError("Unknown version type")
        if k in slots or version.get("lang") != ("en" if k == "source" else "zh"):
            raise ValueError("Bad WMT side")
        strings = {}
        for segment in version.iter("seg"):
            i = int(segment.attrib["id"])
            s = writing.clean(segment.text or "")
            if i in strings or not s or len(segment):
                raise ValueError("Invalid segment")
            strings[i] = s
        current = set(strings)
        if (ids is not None and current != ids) or current != set(range(1, len(current) + 1)):
            raise ValueError("Non-consecutive segment indices")
        slots[k] = strings
        ids = current
    systems = sorted(set(slots) - {"source", *HUMAN})
    if not ids or len(systems) != N_SYSTEMS or (set(HUMAN) | {"source"}) - slots.keys():
        raise ValueError("Missing translation")
    for i in sorted(ids):
        yield (
            identifier(key, i),
            uid("news-translation-doc", key),
            slots["source"][i],
            {k: slots[k][i] for k in (*HUMAN, *systems)},
        )


def items():
    if sha256(SOURCE) != DIGESTS["news"]:
        raise ValueError("Unexpected WMT news file")
    root = ET.parse(SOURCE).getroot()
    docs = [d for d in root if d.get("origlang") == "en" and "testsuite" not in d.attrib]
    if len(docs) != GROUPS or len({d.attrib["id"] for d in docs}) != GROUPS:
        raise ValueError("Changed document sample")
    all_ids = set()
    versions = None
    for d in docs:
        for c, g, text, translations in parse(d):
            if c in all_ids or (versions is not None and versions != set(translations)):
                raise ValueError("Changed system set or duplicate item")
            all_ids.add(c)
            versions = set(translations)
            yield c, g, text, translations
    if len(all_ids) != ITEMS:
        raise ValueError("Changed segment sample")


def control(wins, losses):
    n = wins + losses
    if n < 10:
        return False
    return sum(math.comb(n, k) for k in range(losses + 1)) / (1 << n) < 0.05


def ratings(source, cases, names):
    """User identifiers live only here. A segment's column is zero-based in DA and one-based in XML."""
    raw = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    checked = set()
    used = set()
    for line in source:
        if len(line) != 11:
            raise ValueError("Unexpected DA schema")
        user, name, num, q, src, dest, rating, doc, whole, *_ = line
        if (src, dest) != ("eng", "zho"):
            continue
        if whole == "True":
            counts["whole"] += 1
            continue
        if whole != "False" or q not in ("TGT", "BAD"):
            raise ValueError("Unknown assessment kind")
        key = identifier(doc, int(num) + 1)
        v = float(rating)
        if key not in cases or name not in names or not 0 <= v <= 100:
            raise ValueError("Unmatched DA row")
        counts[q] += 1
        raw[user][key, name, q].append(v)
        if q == "TGT":
            checked.add(key)
            used.add(name)
    if checked != cases or used != names:
        raise ValueError("Incomplete DA alignment")
    counts["judges"] = len(raw)
    task = defaultdict(lambda: defaultdict(list))
    for bucket in raw.values():
        pooled = {key: fmean(vals) for key, vals in bucket.items()}
        clean = {(i, sys): z for (i, sys, q), z in pooled.items() if q == "TGT"}
        bad = {(i, sys): z for (i, sys, q), z in pooled.items() if q == "BAD"}
        overlap = clean.keys() & bad.keys()
        wins = sum(clean[k] > bad[k] for k in overlap)
        losses = sum(clean[k] < bad[k] for k in overlap)
        counts["targets_collapsed"] += len(clean)
        counts["checks_matched"] += len(overlap)
        counts["checks_unmatched"] += len(bad) - len(overlap)
        counts["higher"] += wins
        counts["lower"] += losses
        counts["tied"] += len(overlap) - wins - losses
        mu = fmean(clean.values())
        sd = pstdev(clean.values())
        passed = control(wins, losses) and sd > 0
        counts["ineligible_variance"] += int(sd == 0)
        if passed:
            counts["valid_judges"] += 1
            counts["valid_collapsed"] += len(clean)
        for key, v in clean.items():
            if sd:
                standardized = (v - mu) / sd
                task[key]["all"].append((v, standardized))
                if passed:
                    task[key]["verified"].append((v, standardized))

    def pack(values):
        if not values:
            return None
        raw, normalized = zip(*values, strict=True)
        return dict(n=len(raw), raw=fmean(raw), z=fmean(normalized))

    combined = {k: {mode: pack(t[mode]) for mode in ("all", "verified")} for k, t in task.items()}
    counts["scored_outputs"] = sum(bool(v["all"]) for v in combined.values())
    counts["verified_outputs"] = sum(bool(v["verified"]) for v in combined.values())
    return combined, dict(counts)


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def earlier():
    from .fragments import pairs

    columns = schema(DOMAIN)["columns"]
    known = {r["case"]: r for r in matrix(DOMAIN)}
    keys = set()
    for row in pairs(DOMAIN):
        ref = known.pop(row["case"])
        if row["group"] != ref["group"] or ref["x"] != [
            vector(columns, writing.features(row[k])) for k in ("human", "ai")
        ]:
            raise ValueError("Wrong earlier news translations")
        keys.update(normalized(row[k]) for k in ("context", "human", "ai"))
    if known:
        raise ValueError("Incomplete earlier news translations")
    keys.discard("")
    return keys


def flags(text, expected, corrected, references):
    bare = normalized(text)
    return dict(
        exact=[text == t for t in references],
        same=[bool(bare) and normalized(t) == bare for t in references],
        strict=anchor_counts(expected, quality.anchors(text)),
        relaxed=anchor_counts(expected, relaxed(text)),
        corrected=anchor_counts(corrected, quality.anchors(punctuation(text))),
        extended=anchor_counts(corrected, relaxed(punctuation(text))),
    )


def export():
    original = list(items())
    cases = {r[0] for r in original}
    names = list(original[0][-1])
    if sha256(RATINGS) != DIGESTS["ratings"]:
        raise ValueError("Different direct assessments")
    with RATINGS.open("r", encoding="utf-8", newline="") as stream:
        scores, info = ratings(csv.reader(stream), cases, set(names))
    primary = earlier()
    s = schema(DOMAIN)
    overlap = Counter()

    def generate():
        for case, group, src, translations in sorted(original):
            refs = [translations[k] for k in HUMAN]
            collisions = [normalized(x) in primary for x in (src, *refs)]
            for k, seen in zip(("source", *HUMAN), collisions, strict=True):
                overlap[k] += int(seen)
            overlap["any"] += int(any(collisions))
            expected = quality.anchors(src)
            corrected = quality.anchors(punctuation(src))
            sides = {}
            for k, text in translations.items():
                sides[k] = dict(
                    x=vector(s["columns"], writing.features(text)),
                    da=scores.pop((case, k), dict(all=None, verified=None)),
                    **flags(text, expected, corrected, refs),
                )
            yield dict(case=case, group=group, repeated=collisions, outputs=sides)

    write(CASES, generate())
    if scores:
        raise ValueError("Incomplete DA join")
    data = dict(
        version=2,
        source=DIGESTS,
        systems=names[2:],
        reference=list(HUMAN),
        cases=ITEMS,
        groups=GROUPS,
        earlier=s["sha256"],
        overlap=dict(overlap),
        ratings=info,
        sha256=sha256(CASES),
    )
    save_json(INDEX, data)
    print("English to Chinese", ITEMS, GROUPS, names[:2], len(names) - 2, "systems", dict(overlap), info)


def checked():
    index = load_json(INDEX)
    if (
        index["sha256"] != sha256(CASES)
        or index["source"] != DIGESTS
        or index["earlier"] != schema(DOMAIN)["sha256"]
    ):
        raise ValueError("Stale held translations")
    seen = set()
    groups = set()
    versions = {*HUMAN, *index["systems"]}
    for row in read(CASES):
        if row["case"] in seen or set(row["outputs"]) != versions or len(row["repeated"]) != 3:
            raise ValueError("Duplicate or missing translation")
        seen.add(row["case"])
        groups.add(row["group"])
        yield row
    if len(seen) != ITEMS or len(groups) != GROUPS or len(versions) != N_SYSTEMS + 2:
        raise ValueError("Unmatched article count")


if __name__ == "__main__":
    export()
