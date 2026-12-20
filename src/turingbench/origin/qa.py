"""Match HC3 controls to earlier Q&A archives before admitting the pair."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import RAW, read, row, summarize, uid, write
from .join_text import overlap
from .samples_text import clean, eligible
from .social_zh import norm

CASES = Path("work/qa-cases.jsonl.gz")


def normalize_answer(value):
    # Undo common tokenization artefacts symmetrically, including English contractions.
    value = clean(value)
    value = re.sub(r"\s+(n't|'s|'d|'ll|'m|'ve|'re)\b", r"\1", value, flags=re.I)
    value = re.sub(r"\s+([.,!?:;%)\]])", r"\1", value)
    value = re.sub(r"([(\[])\s+", r"\1", value)
    value = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", value)
    return re.sub(r'" +([^"]+?) +"', r'"\1"', value)


def candidates(lang):
    folder = RAW / "eli5"
    if lang == "en":
        ids = json.loads((folder / "split.json").read_text())
        # The mirror reshuffles the release partitions and concatenates all three forums.
        # Verify membership in the historical ID inventory before making our own group split.
        allowed = {forum: set().union(*parts.values()) for forum, parts in ids.items()}
        for stem in ("train", "validation", "test"):
            f = folder / (stem + ".json")
            for rec in read(f):
                if rec["q_id"] not in allowed[rec["subreddit"]] or not rec["title"]:
                    continue
                for t, a in zip(rec["answers"]["text"], rec["answers"]["a_id"]):
                    yield f, rec["q_id"] + "-" + a, rec["title"], t, 2019
    else:
        for corpus, answer, year, parts in (
            ("baike_qa", "answer", 2018, ("train", "valid")),
            ("webtext_zh", "content", 2019, ("train", "valid", "testa")),
        ):
            for part in parts:
                f = folder / f"{corpus}_{part}.json"
                for i, rec in enumerate(read(f)):
                    if rec.get("title") and rec.get(answer):
                        yield f, str(i), rec["title"], rec[answer], year


def find(lang):
    name = "hc3-en.jsonl" if lang == "en" else "hc3-open.jsonl"
    choices = defaultdict(list)
    for i, r in enumerate(read(RAW / name)):
        q = normalize_answer(r["question"])
        if not r["chatgpt_answers"] or not 6 <= len(q) <= 1000:
            continue
        a = normalize_answer(r["chatgpt_answers"][0])
        if not 30 <= len(a) <= 3000 or not eligible(a, q):
            continue
        for t in r["human_answers"]:
            if t and 30 <= len(t) <= 3000:
                choices[norm(t)].append((i, q, a))
    found = {}
    for f, loc, title, t, year in candidates(lang):
        if not t or not 30 <= len(t) <= 3000:
            continue
        matches = choices.get(norm(t))
        if not matches:
            continue
        h = normalize_answer(t)
        if not eligible(h) or "URL_" in h or "[removed]" in h:
            continue
        for i, q, a in matches:
            title_key = norm(title)
            if len(title_key) < (7 if lang == "en" else 4) or title_key not in norm(q):
                continue
            r = row(
                "open-qa",
                f.relative_to(RAW).as_posix(),
                loc,
                "qa:" + title_key,
                h,
                year=year,
                lang=lang,
                model="hc3-chatgpt",
                ai=a,
                ai_source=name,
                ai_locator=i,
                context=q,
                task="open-qa",
            )
            if i not in found or r["case"] < found[i]["case"]:
                found[i] = r
    print(lang, "eligible question matches", len(found))
    return list(found.values())


def prepare():
    data = find("en") + find("zh")
    used = set()
    rows = []
    for r in sorted(data, key=lambda x: uid("sample-qa", x["case"])):
        keys = {norm(r[w]) for w in ("human", "ai", "context")}
        if used & keys or "" in keys or r["group"] in used:
            continue
        used.update(keys)
        used.add(r["group"])
        rows.append(r)
    reject = overlap(rows, ("human", "context", "ai"))
    rows = [r for r in rows if r["case"] not in reject]
    print(Counter(r["source"] for r in rows))
    summarize(rows)
    write(CASES, rows)


def assemble():
    extra = {r["case"]: r for r in read("work/qa-q4.jsonl")}
    data = list(read(CASES))
    for r in data:
        if r["split"] == "test":
            other = extra.pop(r["case"])
            assert other["model"] == "q4"
            if other["generated"]:
                r["variants"] = {"q4-qa": normalize_answer(other["generated"])}
                r["flags"] = {"q4_clipped": other["clipped"], "q4_prompt": other["prompt_hash"]}
    assert not extra
    write("work/qa.jsonl.gz", data)
    summarize(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "assemble"])
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else assemble)()
