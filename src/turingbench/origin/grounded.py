"""Independent reading tasks. Keep paragraphs, prompts, labels and answers in the private workspace."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import DATA, RESULTS, save_json
from .common import RAW, read, uid, write
from .samples_text import eligible

LOCATION = RAW / "grounded"
PREPARED = Path("work/grounded/tasks.jsonl.gz")
PUBLISHED = DATA / "grounded.jsonl.gz"
SETS = ("cmrc", "squad")
LIMIT = 1200
FILTER = re.compile(
    r"(?i)\b(?:warfare|soldiers?|army|military|assault|violent|terroris\w*|combat|gun\w*|rocket\w*|"
    r"armament\w*|blades?|missile\w*|knife|knives|wounds?|munitions?|shoo?t|shooting|police|"
    r"disease\w*|treatment\w*|infection\w*|cells?|enzymes?|bacterial|dna|rna|protein\w*|microb\w*|"
    r"mutat\w*|biological|laborator\w*|chemist\w*|vaccine\w*|disorder\w*|toxic\w*|clinical|"
    r"hack\w*|encrypt\w*|security|vulnerab\w*)\b|"
    r"[弹槍枪炮军軍武械杀殺刀剑爆毒病菌酶药傷伤医癌]|战争|战斗|攻击|部队|恐怖|細胞|细胞|实验|"
    r"生物|培育|治愈|治疗|黑客|攻击|核酸|蛋白|克隆|序列|疫苗|武装|地址|邮编|联络|電話|电话|"
    r"no_answer|ignore (?:all|previous)|忽略上|[<>]"
)
BOUNDARIES = re.compile(r'(?<=[。！？])|(?<=[.!?])\s+(?=[A-Z"“])')
WORDS = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff\d]+|\d+")

REQUEST = {
    "cmrc": "仅根据段落回答问题，摘录最简短的完整原文片段。段落没有提供答案时只写 NO_ANSWER。只输出答案，不加解释或引号。\n段落\n{}\n问题\n{}",
    "squad": "Use only the paragraph to answer the question. Copy the shortest complete answer span verbatim. If the paragraph does not provide the answer, respond with NO_ANSWER. Output only the answer, without explanation or quotes.\nParagraph\n{}\nQuestion\n{}",
}


def tokens(s):
    return WORDS.findall(unicodedata.normalize("NFKC", s).casefold())


def norm(s):
    return "".join(tokens(s))


def evidence_edits(passage, question, answers):
    """Delete one complete source sentence or the closest-sized different sentence."""
    if not answers:
        return
    chunks = [s.strip() for s in BOUNDARIES.split(passage) if s.strip()]
    if len(chunks) < 3:
        return
    refs = {norm(s) for s in answers}
    if not all(refs) or any(w in norm(question) for w in refs):
        return
    normalized = [norm(s) for s in chunks]
    candidates = [i for i, s in enumerate(normalized) if all(w in s for w in refs)]
    if len(candidates) != 1:
        return
    i = candidates[0]
    j = min((k for k in range(len(chunks)) if k != i), key=lambda k: abs(len(chunks[k]) - len(chunks[i])))

    def omit(k):
        # Preserve both the original whitespace and the punctuation of every retained sentence.
        segments = []
        pos = 0
        for segment in chunks:
            at = passage.index(segment, pos)
            segments.append((at, at + len(segment)))
            pos = at + len(segment)
        a, b = segments[k]
        return (passage[:a] + passage[b:]).strip()

    removed, placebo = omit(i), omit(j)
    if min(len(removed), len(placebo)) < max(100, 0.4 * len(passage)):
        return
    if any(a in norm(removed) for a in refs) or any(a not in norm(placebo) for a in refs):
        return
    return removed, placebo


def source(name):
    archive = json.loads((LOCATION / f"{name}.json").read_text(encoding="utf-8"))
    if name == "cmrc":
        for v in archive:
            for q in v["qas"]:
                yield v["title"], v["context_text"], q["query_text"], False, q["answers"], [], q["query_id"]
    elif name == "squad":
        for v in archive["data"]:
            for p in v["paragraphs"]:
                for q in p["qas"]:
                    yield (
                        v["title"],
                        p["context"],
                        q["question"],
                        q["is_impossible"],
                        [a["text"] for a in q["answers"]],
                        [a["text"] for a in q.get("plausible_answers", [])],
                        q["id"],
                    )
    else:
        raise ValueError("Unknown reading source")


def choose(name):
    counts = Counter()
    pool = defaultdict(lambda: defaultdict(list))
    seen = set()
    for title, p, q, unknown, answers, lures, key in source(name):
        counts["records"] += 1
        if any(not isinstance(a, str) for a in answers):
            counts["non_string_annotation"] += 1
            continue
        refs = [a.strip() for a in answers]
        if not unknown and (len(refs) < 3 or not all(norm(a) and a in p for a in refs)):
            counts["no_3_spans"] += 1
            continue
        if unknown and refs:
            raise ValueError("Unexpected answer")
        fields = title, p, q, *answers, *lures
        if not eligible(*fields) or FILTER.search(" ".join(fields)):
            counts["scope"] += 1
            continue
        if len((p + q).encode("utf-8")) > 1490:
            counts["budget"] += 1
            continue
        group = uid("reading", name, norm(title))
        case = uid("reading-item", name, key)
        if (p, q) in seen:
            counts["duplicate"] += 1
            continue
        seen.add((p, q))
        record = dict(
            item=case,
            dataset=name,
            group=group,
            impossible=unknown,
            passage=p,
            question=q,
            answers=refs,
            lures=lures,
        )
        pool[unknown][uid(p)].append(record)
    selected = []
    for unknown, passages in sorted(pool.items()):
        seq = [sorted(v, key=lambda r: uid("choice", r["item"])) for _, v in sorted(passages.items())]
        all_rows = [v for turn in itertools.zip_longest(*seq) for v in turn if v]
        counts["eligible_no" if unknown else "eligible_yes"] = len(all_rows)
        selected.extend(all_rows[:LIMIT])
    counts["selected"] = len(selected)
    counts["impossible"] = sum(r["impossible"] for r in selected)
    counts["groups"] = len({r["group"] for r in selected})
    return counts, selected


def prepare():
    records = []
    stats = {}
    for name in SETS:
        counts, rows = choose(name)
        for v in rows:
            v["passages"] = {"base": v.pop("passage")}
            edited = evidence_edits(v["passages"]["base"], v["question"], v["answers"])
            if edited:
                counts["edited_pairs"] += 1
                v["passages"].update(removed=edited[0], placebo=edited[1])
            records.append(v)
        print(name, counts, flush=True)
        stats[name] = counts
    if len(records) != len({v["item"] for v in records}):
        raise ValueError("Duplicate question records")
    write(PREPARED, records)
    save_json(RESULTS / "grounded-inputs.json", stats)


def case_id(record, kind):
    return uid("grounded", record["item"], kind)


def jobs():
    for r in read(PREPARED):
        for k, passage in r["passages"].items():
            yield dict(
                case=case_id(r, k),
                sample_seed=r["item"],
                domain=r["dataset"] + "-" + k,
                task="extract",
                max_tokens=96,
                instruction=REQUEST[r["dataset"]].format(passage, r["question"]),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare",))
    p.parse_args()
    prepare()
