"""Draw new 2019 products and vary the inventory source while holding generated length requests fixed."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from . import briefs, challenge_generate, zh_history
from .catalog import DATA, load_json, save_json, sha256
from .challenge_files import MODELS
from .common import read, uid, write
from .samples_text import clean, eligible

HOME = DATA / "challenge" / "catalogue"
INFO = HOME / "selection.json"
RESULTS = HOME / "measurements.jsonl.gz"
EDGES = HOME / "overlap.jsonl.gz"
RECEIPT = HOME / "generation.json"
WORK = Path("work/catalogue")
INPUTS = WORK / "private.jsonl.gz"
GENERATIONS = WORK / "answers"
D = "copywriting"
VERSION = "catalogue-2019-v1"
CATEGORIES = ("上衣", "裙", "裤")
COLORS = tuple(s + "色" for s in "黑白红蓝绿黄粉灰")
SIDES = ("original", *MODELS)
ARMS = ("early", "aligned", "changed")
SETS = ("both", "early", "aligned")
ADVICE = (
    "依据这组服装属性写一段贴合商品的中文电商文案。约90字。只输出新写的正文，不要标题、说话人标签或说明。\n"
)
LIMIT = 400


def canonical(r):
    return tuple(sorted({v.casefold() for v in zh_history.attr(r)}))


def values(attrs):
    return {
        briefs.tokens(v)
        for k, v in (s.split("#") for s in attrs)
        if k != "类型" and len(briefs.tokens(v)) >= 2
    }


def variants(case, attrs):
    entries = [s.split("#") for s in attrs]
    colors = [v for k, v in entries if k == "颜色"]
    if len(colors) != 1 or colors[0] not in COLORS:
        return None
    old = colors[0]
    other = [v for k, v in entries if k != "颜色"]
    if any(old in v for v in other):
        return None
    choices = [v for v in COLORS if v != old and not any(v in term for term in other)]
    if not choices:
        return None
    new = min(choices, key=lambda v: uid(VERSION, "color", case, v))
    edited = sorted(["颜色#" + new if k == "颜色" else k + "#" + v for k, v in entries])
    return dict(old=old, new=new, context="*".join(edited))


def joined_archive():
    """Only unique product keys. Never save the merchant's key in the public files."""
    wanted = {int(r["locator"]): r["case"] for r in read("work/text.jsonl.gz") if r["domain"] == D}
    used = {r["case"]: r for r in read(zh_history.TEXTS)}
    if len(used) != 3598 or set(wanted.values()) != set(used):
        raise ValueError("Inconsistent earlier product ids")
    with ZipFile(zh_history.AD) as z:
        index = {}
        for member in (zh_history.TRAINING, zh_history.ORIGINAL, zh_history.ASSIGNED):
            if z.getinfo(member).date_time[:3] != (2019, 10, 4):
                raise ValueError("Unexpected archival date")
        with z.open(zh_history.TRAINING) as f:
            for i, line in enumerate(f):
                if i in wanted:
                    k = zh_history.identifier(json.loads(line))
                    if k in index:
                        raise ValueError("Ambiguous training key")
                    index[k] = used[wanted.pop(i)]
        if wanted:
            raise ValueError("Incomplete comparison set")
        raw = {}
        previous = set()
        seen_text = {
            briefs.tokens(value[k]) for value in used.values() for k in ("study", "assigned", "original")
        }
        seen_tables = {
            tuple(sorted(set(value["context"].casefold().replace(" ", "").split("*"))))
            for value in used.values()
        }
        with z.open(zh_history.ORIGINAL) as f:
            for i, line in enumerate(f):
                item = json.loads(line)
                key = zh_history.identifier(item)
                hist = key in index
                early = canonical(item)
                text = clean(item["desc"].removeprefix("设计亮点"))
                if hist:
                    seen_tables.add(early)
                    seen_text.add(briefs.tokens(text))
                if key in raw or not item["desc"].startswith("设计亮点"):
                    raw[key] = None
                else:
                    raw[key] = (i, text, early)
        assigned = {}
        with z.open(zh_history.ASSIGNED) as f:
            for line in f:
                item = json.loads(line)
                key = zh_history.identifier(item)
                table = canonical(item)
                if key in index:
                    seen_tables.add(table)
                    seen_text.add(briefs.tokens(zh_history.joined(item["desc"])))
                    previous.add(key)
                assigned[key] = table if key not in assigned else None
    if set(assigned) != set(raw) or previous != set(index):
        raise ValueError("Archive key sets differ")
    counts = Counter()
    old = Counter()
    new = []
    for key, entry in raw.items():
        counts["keys"] += 1
        aligned = assigned[key]
        if key in index:
            counts["prior"] += 1
            prev = index[key]
            if prev["split"] == "test" and prev["flags"]["attributes_same"]:
                if entry is None or not aligned or prev["original"] != entry[1]:
                    raise ValueError("Mismatched older example")
                a, b = set(entry[2]), set(aligned)
                if b != set(prev["context"].casefold().replace(" ", "").split("*")):
                    raise ValueError("Unexpected preprocessed table")
                old.update(
                    products=1,
                    early=len(a),
                    aligned=len(b),
                    common=len(a & b),
                    early_only=len(a - b),
                    aligned_only=len(b - a),
                    same=int(a == b),
                    type_conflict=int(any(v.startswith("类型#") for v in a - b)),
                )
            continue
        if entry is None or aligned is None:
            counts["nonunique_or_format"] += 1
            continue
        i, text, early = entry
        kinds = [v for v in early if v.startswith("类型#")]
        if (
            len(kinds) != 1
            or kinds != [v for v in aligned if v.startswith("类型#")]
            or kinds[0][3:] not in CATEGORIES
        ):
            counts["category"] += 1
            continue
        if any(s.count("#") != 1 or "*" in s or not s.split("#")[-1] for s in (*early, *aligned)):
            counts["format"] += 1
            continue
        if min(len(values(early)), len(values(aligned))) < 2:
            counts["short_table"] += 1
            continue
        if not 45 <= len(briefs.tokens(text)) <= 180:
            counts["length"] += 1
            continue
        combined = " ".join((text, *early, *aligned))
        if not eligible(combined) or any(k in combined.casefold() for k in ("<unk>", "brand", "<", ">")):
            counts["scope"] += 1
            continue
        new.append((uid(VERSION, i), text, kinds[0][3:], early, aligned))
    return counts, old, new, seen_tables, seen_text


def prepare():
    counts, old, rows, tables, texts = joined_archive()
    per = Counter()
    out = []
    for case, text, kind, early, aligned in sorted(rows):
        if per[kind] >= LIMIT:
            counts["beyond_limit"] += 1
            continue
        if early in tables or aligned in tables or briefs.tokens(text) in texts:
            counts["same_table_or_text"] += 1
            continue
        per[kind] += 1
        tables.update([early, aligned])
        texts.add(briefs.tokens(text))
        out.append(
            dict(
                case=case,
                year=2019,
                kind=kind,
                human=text,
                early=early,
                aligned=aligned,
                change=variants(case, early),
            )
        )
    if (
        old["products"] != 514
        or set(per) != set(CATEGORIES)
        or len(out) + sum(v for k, v in counts.items() if k != "keys") != counts["keys"]
    ):
        raise ValueError("Product accounting error")
    write(INPUTS, out)
    stats = dict(
        counts=dict(counts),
        prior=dict(old),
        study=len(out),
        categories=dict(per),
        changed=sum(r["change"] is not None for r in out),
        identical=sum(r["early"] == r["aligned"] for r in out),
    )
    save_json(
        INFO,
        dict(
            version=VERSION,
            source=sha256(zh_history.AD),
            archive=sha256(zh_history.ADS),
            inputs=sha256(INPUTS),
            stats=stats,
        ),
    )
    print(stats, flush=True)


def subjects():
    meta = load_json(INFO)
    if meta["version"] != VERSION or meta["inputs"] != sha256(INPUTS):
        raise ValueError("Rebuild catalogue selection")
    return list(read(INPUTS))


def request(r, arm):
    if arm == "changed":
        context = r["change"]["context"]
    else:
        context = "*".join(r[arm])
    return dict(
        case=uid(VERSION, "input", r["case"], context),
        sample_seed=r["case"],
        task="catalogue",
        source="phvm",
        domain=D,
        max_tokens=256,
        instruction=ADVICE + context,
    )


def arms(r):
    return ARMS if r["change"] else ARMS[:2]


def jobs():
    seen = set()
    for r in subjects():
        for arm in arms(r):
            req = request(r, arm)
            if req["case"] not in seen:
                seen.add(req["case"])
                yield req


def dictionaries(r):
    a, b = values(r["early"]), values(r["aligned"])
    return dict(both=a & b, early=briefs.distinguish(a, b), aligned=briefs.distinguish(b, a))


def score(text, targets, edit):
    seq = briefs.tokens(text)
    details = dict(units=len(seq), present=bool(text.strip()))
    for v, content in (("full", seq), ("lead", seq[:80])):
        details[v] = {k: sum(briefs.contains(content, t) for t in targets[k]) for k in SETS}
    if edit:
        details["color"] = [briefs.contains(seq, briefs.tokens(edit[k])) for k in ("old", "new")]
    return details


def item(r, answers):
    targets = dictionaries(r)
    obs = dict(
        case=r["case"],
        year=r["year"],
        category=r["kind"],
        equal=r["early"] == r["aligned"],
        counts={k: len(v) for k, v in targets.items()},
        original=score(r["human"], targets, r["change"]),
        models={},
    )
    early = [briefs.tokens(r["human"])]
    for name in MODELS:
        by_arm = {}
        for arm in arms(r):
            rec = answers[name][request(r, arm)["case"]]
            by_arm[arm] = {
                **score(rec["answer"], targets, r["change"]),
                **{k: rec[k] for k in ("tokens", "clipped", "input_tokens")},
            }
            if arm == "early":
                early.append(briefs.tokens(rec["answer"]))
        obs["models"][name] = by_arm
    attrs = {briefs.tokens(k.split("#")[1]) for k in r["early"]}
    n = min(briefs.LIMIT, *map(len, early))
    grams = [briefs.windows(seq, attrs, n)[-1] for seq in early]
    obs["n"] = n
    obs["sizes"] = [sum(g.values()) for g in grams]
    entry = (r["kind"], attrs, grams) if min(obs["sizes"]) >= 10 else None
    return obs, entry


def pairs(entries):
    for (i, (a, p, x)), (j, (b, q, y)) in combinations(entries.items(), 2):
        if a != b and not p & q:
            yield [i, j, [briefs.counts(u, v) for u, v in zip(x, y, strict=True)]]


def package():
    todo = {t["case"]: t for t in jobs()}
    answers = {m: challenge_generate.read_existing(m, todo, GENERATIONS) for m in MODELS}
    if any(set(a) != set(todo) for a in answers.values()):
        raise ValueError("Missing product generation")
    entries = {}
    obs = []
    for i, r in enumerate(subjects()):
        record, entry = item(r, answers)
        obs.append(record)
        if entry:
            entries[i] = entry
    write(RESULTS, obs)
    write(EDGES, pairs(entries))
    save_json(
        RECEIPT,
        dict(
            version=VERSION,
            selection=sha256(INFO),
            measurements=sha256(RESULTS),
            overlap=sha256(EDGES),
            sources=list(SIDES),
            outputs={m: sha256(GENERATIONS / (m + ".jsonl")) for m in MODELS},
            unique=len(todo),
            possible=len(entries),
        ),
    )
    print(len(obs), len(todo), len(entries), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "package"))
    if p.parse_args().mode == "prepare":
        prepare()
    else:
        package()
