"""Cross-excerpt support for technical continuations. No words, proposal titles or passage locators leave the workspace."""

from __future__ import annotations

import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import archive_inputs as task
from . import archive_set, writing
from .catalog import DATA, RESULTS, save_json, schema, sha256, vector
from .common import RAW, read, uid, write

DOMAINS = ("architecture", "technical-blog")
VERSIONS = ("human", "ai", *task.ALTERNATES)
ARCHIVES = ("peps.zip", "rfc.zip", "swift.zip", "oi.zip", "go.zip", "rustblog.zip", "meituan")
MEASURES = DATA / "technical/observations.jsonl.gz"
INDEX = DATA / "technical/manifest.json"
SUMMARY = RESULTS / "technical.json"
MIN_LENGTH = 20
SHINGLE = 12
REPOS = {
    "pep": ("peps.zip", r"pep-(\d+)\.(?:txt|rst)"),
    "se": ("swift.zip", r"proposals/(\d+)-[^/]+\.md"),
    "rfc": ("rfc.zip", r"text/(\d+)-[^/]+\.md"),
}
FORMAL = re.compile(
    r"(?<![a-zA-Z0-9_])([a-zA-Z][a-zA-Z0-9_]*(?:(?:\.|::|_)[a-zA-Z_][a-zA-Z0-9_]*)*)(?![a-zA-Z0-9_])"
)
MARKED = re.compile(r"[a-z][A-Z]|[A-Z]{2}[a-z]|_|\d|\.|::")
ABBR = re.compile(r"^[A-Z]{2,10}$")
DIGITS = re.compile(r"(?<![a-zA-Z0-9_])\d+(?:[.,]\d+)*(?![a-zA-Z0-9_])")
HAN = re.compile(r"(?=([\u3400-\u9fff]{2}))")
REF = re.compile(
    r"(?i)(?<![a-z0-9_])(?:(pep|se)[ -]?#?|(?:(?:rust\s+)?(rfc))[ -]?#?)([0-9]{1,5})(?![a-zA-Z0-9_])"
)


def clean(text):
    return unicodedata.normalize("NFKC", text).strip()


def units(text):
    return writing.TOKEN.findall(text.lower())


def prefix(text, n):
    if n < 1:
        raise ValueError("Missing length")
    matches = list(writing.TOKEN.finditer(text))
    if len(matches) < n:
        raise ValueError("Insufficient units")
    if len(matches) == n:
        return text
    return text[: matches[n].start()].rstrip()


def shingles(text):
    w = units(text)
    return {tuple(w[i : i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def terms(text):
    """Track lexical candidates and visible identifier shapes independently of the domain counts."""
    words = set(HAN.findall(text))
    names = set()
    for m in FORMAL.finditer(text):
        word = m[1]
        atom = word.lower()
        if word.isalpha() and len(word) >= 3:
            words.add(atom)
        if len(word) >= 2 and (
            MARKED.search(word)
            or ABBR.fullmatch(word)
            or text[m.end() :].startswith("(")
            and atom not in {"if", "or", "for", "in", "not", "and", "while"}
        ):
            names.add(atom)
    return dict(words=words, names=names, numbers=set(DIGITS.findall(text)))


def all_terms(text):
    return set(HAN.findall(text)) | {r[1].lower() for r in FORMAL.finditer(text)} | set(DIGITS.findall(text))


def has_condition(text, *, extended=False, absent=()):
    for sentence in writing.SENT.split(text):
        if writing.RULES["condition"].search(sentence) or extended and re.search(r"\bwhen\b", sentence, re.I):
            t = terms(sentence)
            if (t["numbers"] | t["names"]).difference(absent):
                return 1
    return 0


def references(text, family):
    """Plain RFC may refer to non-Rust specifications. Accept it only within the Rust archive."""
    result = set()
    for m in REF.finditer(text):
        kind = (m[1] or m[2]).lower()
        if kind == "rfc" and family != "rfc.zip" and not m[0].lower().startswith("rust"):
            continue
        if kind == "se" and "-" not in m[0]:
            continue
        result.add((kind, int(m[3])))
    return result


def catalog():
    items = set()
    for kind, (name, pattern) in REPOS.items():
        with zipfile.ZipFile(RAW / name) as z:
            for path in z.namelist():
                match = re.fullmatch(pattern, path.partition("/")[2])
                if match:
                    items.add((kind, int(match[1])))
    if any(sum(k == kind for k, n in items) < 100 for kind in REPOS):
        raise ValueError("Sparse proposal list")
    return items


@dataclass
class Snippet:
    case: str
    text: str

    def __post_init__(self):
        self.tokens = shingles(self.text)
        self.lex = all_terms(self.text)
        self.n = len(units(self.text))


def details(text, context, local, other, rare, exclusive, citations):
    t = terms(text)
    names = t["names"] - context
    vocab = ((t["words"] & rare) | names) - context
    digits = t["numbers"] - context
    return dict(
        length=len(units(text)),
        technical=len(vocab),
        names=len(names),
        numbers=len(digits),
        specific=len((vocab & local) - other),
        supported=len(vocab & local),
        exclusive=len(vocab & local & exclusive),
        exclusive_names=len(names & local & exclusive),
        other_only=len((vocab & other) - local),
        shared=len(vocab & local & other),
        neither=len(vocab - local - other),
        identifiers=len((names & local) - other),
        name_else=len(names & local),
        digit_else=len(digits & local),
        any_name=int(bool(names)),
        any_number=int(bool(digits)),
        condition=has_condition(text),
        extended=has_condition(text, extended=True),
        grounded_new=has_condition(text, absent=context),
        cited=len(citations[0]),
        known=len(citations[0] & citations[1]),
    )


def load(d):
    kept = {r["case"] for r in archive_set.selected(d) if r["split"] == "test"}
    source = {q["case"]: q for q in read("work/text.jsonl.gz") if q["case"] in kept}
    if set(source) != kept:
        raise ValueError("Missing technical sources")
    cols = schema(d)["columns"]
    for row, versions, observations in task.texts(d):
        if row["case"] not in kept:
            continue
        q = source.pop(row["case"])
        if (
            any(row[k] != q[k] for k in ("group", "split", "lang", "year"))
            or q["human"] != versions["human"]
            or q["ai"] != versions["ai"]
            or q["task"] != "continue"
            or any(vector(cols, writing.features(value)) != observations[k] for k, value in versions.items())
        ):
            raise ValueError("Wrong held-out continuation")
        family = q["source"].partition("/")[0]
        if family not in ARCHIVES:
            raise ValueError("Unknown technical archive")
        document = uid("technical", q["source"], q["locator"].rsplit("#", 1)[0])
        yield dict(
            case=row["case"],
            group=row["group"],
            domain=d,
            archive=family,
            doc=document,
            lang=q["lang"],
            context=clean(q["context"]),
            text={k: clean(v) for k, v in versions.items()},
        )
    if source:
        raise ValueError("Missing private responses")


def comparisons(rows, known):
    """All source dictionaries are built before evaluating any system-specific words."""
    blocks = defaultdict(list)
    groups = defaultdict(set)
    corpora = defaultdict(set)
    documents = defaultdict(set)
    for r in rows:
        family, doc = r["archive"], r["doc"]
        groups[doc].add(r["group"])
        corpora[family].add(doc)
        for t in (r["context"], r["text"]["human"]):
            s = Snippet(r["case"], t)
            blocks[doc].append(s)
            documents[doc].update(s.lex)
    freq = {name: Counter(w for doc in ids for w in documents[doc]) for name, ids in corpora.items()}
    for r in sorted(rows, key=lambda r: r["case"]):
        key, doc, family = r["case"], r["doc"], r["archive"]
        fields = {k: r[k] for k in ("domain", "case", "group", "archive", "doc", "lang")}
        if set(r["text"]) != set(VERSIONS):
            yield dict(**fields, reason="incomplete")
            continue
        fields["references"] = {}
        prior = references(r["context"], family)
        for name, answer in r["text"].items():
            cited = references(answer, family) - prior
            fields["references"][name] = dict(mentions=len(cited), known=len(cited & known))
        used = shingles(r["context"]) | shingles(r["text"]["human"])
        eligible = [s for s in blocks[doc] if s.case != key and not (s.tokens & used)]
        n = sum(q.n for q in eligible)
        if not n:
            yield dict(**fields, reason="no_reference")
            continue
        options = []
        for other in sorted(corpora[family] - {doc}):
            if groups[other] & groups[doc]:
                continue
            # Apply the same contamination rule to the negative control.
            parts = [s for s in blocks[other] if not (s.tokens & used)]
            size = sum(q.n for q in parts)
            if size:
                options.append((abs(n - size), uid("technical-control", key, other), other, size, parts))
        if not options:
            yield dict(**fields, reason="no_control")
            continue
        _, _, alternative, b, peer = min(options)
        local = set.union(*(q.lex for q in eligible))
        comparison = set.union(*(q.lex for q in peer))
        context = all_terms(r["context"])
        nf = len(corpora[family]) - 1
        rare = {t for t, k in freq[family].items() if (k - int(t in documents[doc])) * 10 <= nf}
        # Only the own/control hits can count for the primary lexical score; include absent
        # terms as rare for the additional 'neither' column, using the same pre-existing counts.
        for text in r["text"].values():
            rare.update(terms(text)["words"] - freq[family].keys())
        budget = min(len(units(t)) for t in r["text"].values())
        if budget < 1:
            yield dict(**fields, reason="empty")
            continue
        readings = {}
        exclusive = {w for w in local if freq[family][w] == 1}
        for condition in ("equal", "whole"):
            by_system = {}
            for k in VERSIONS:
                text = r["text"][k]
                if condition == "equal":
                    text = prefix(text, budget)
                ref = references(text, family) - references(r["context"], family)
                obs = details(text, context, local, comparison, rare, exclusive, (ref, known))
                if condition == "equal" and obs["length"] != budget:
                    raise ValueError("Changed equal-length condition")
                by_system[k] = obs
            readings[condition] = by_system
        yield dict(
            **fields,
            reason="kept" if budget >= MIN_LENGTH else "short",
            reference=n,
            reference_parts=len(eligible),
            control=b,
            other=alternative,
            budget=budget,
            **readings,
        )


def build():
    known = catalog()
    data = [row for d in DOMAINS for row in load(d)]
    write(MEASURES, comparisons(data, known))
    rows = list(read(MEASURES))
    info = dict(
        sha256=sha256(MEASURES),
        selection=sha256(archive_set.SELECTION),
        proposal_numbers=dict(Counter(k for k, n in known)),
        catalog=uid("number-index", sorted(known)),
        minimum=MIN_LENGTH,
        overlap=SHINGLE,
        systems=VERSIONS,
    )
    for d in DOMAINS:
        info[d] = dict(Counter(r["reason"] for r in rows if r["domain"] == d))
        print(d, info[d], flush=True)
    save_json(INDEX, info)


if __name__ == "__main__":
    build()
