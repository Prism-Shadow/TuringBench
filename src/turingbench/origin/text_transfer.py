"""Construct previously unused tasks and document all exclusions in the private reconstruction."""

from __future__ import annotations

import csv
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .catalog import RESULTS, save_json, sha256
from .common import RAW, read, row, uid, write
from .samples_text import candidates, clean, eligible, excerpts, zitems
from .writing import TOKEN

ROOT = RAW / "audit-text"
TASKS = Path("work/text-transfer.jsonl.gz")
GENERATIONS = Path("work/challenge/text-transfer")
ARCHIVES = {
    "crosswoz": "context-recall",
    "d2l-zh": "architecture",
    "d2l-en": "architecture",
    "wp2018": "fiction",
}
FIELDS = ("评分", "门票", "价格", "人均消费")
NUMBER = re.compile(r"(?<![0-9.])\d+(?:\.\d+)?(?!\d|\.\d)", re.ASCII)
DIALOG = "crosswoz"
ZERO = re.compile(r"免费|免票|不用(?:门票|钱)|不(?:需|收)(?:要|取)?(?:门票|费用)|无需门票|不要钱")


def number(text):
    import unicodedata

    return [float(n) for n in NUMBER.findall(unicodedata.normalize("NFKC", text))]


def includes(text, target, field):
    return target in number(text) or bool(field == "门票" and target == 0 and ZERO.search(text))


def fingerprint(text):
    return " ".join(t.lower() for t in TOKEN.findall(clean(text)))


def originals():
    for source in ("text", "qa", "abstracts"):
        for r in read(f"work/{source}.jsonl.gz"):
            yield r["human"]
            yield r["ai"]


def books():
    for lang in ("en", "zh"):
        name = "d2l-" + lang
        for article, content in zitems("audit-text/" + name + ".zip", r"^chapter_[^/]+/[^/]+\.md$"):
            chapter = article.split("/")[0]
            if chapter.startswith(("chapter_appendix", "chapter_preface", "chapter_how")):
                continue
            txt = re.sub(r"(?ms)^[ \t]*\x60{3,}.*?^[ \t]*\x60{3,}", "\n\n#\n\n", content)
            pars = re.split(r"\n\s*\n", txt)
            yield from excerpts(
                "architecture",
                name,
                article,
                name + ":" + chapter,
                2021 if lang == "en" else 2020,
                lang,
                pars,
                8,
                technical=True,
                split="external",
                page=uid("d2l-page", name, article),
            )


def detokenize(text):
    text = text.replace("<unk>", " ").replace("<newline>", "\n")
    text = re.sub(r"\s+('(?:s|d|m|re|ll|ve)|n't)\b", r"\1", text, flags=re.I)
    text = re.sub(r"\s+([,.!?;:)\]])", r"\1", text)
    return re.sub(r"([(\[])\s+", r"\1", text)


def stories(counts):
    from .human_ratings import normalize

    with (RAW / "review/hanna_stories_annotations.csv").open(encoding="utf-8", newline="") as src:
        avoid = {normalize(r["Prompt"]) for r in csv.DictReader(src)}
    prompts = None
    # Hash order is independent of archive order. Stop after enough distinct eligible tasks.
    with tarfile.open(RAW / "wp.tar.gz", mode="r|gz") as archive:
        for entry in archive:
            if entry.name == "writingPrompts/test.wp_source":
                prompts = [normalize(b.decode()) for b in archive.extractfile(entry)]
            if entry.name == "writingPrompts/test.wp_target":
                targets = [s.decode() for s in archive.extractfile(entry)]
                break
    if not prompts or len(prompts) != len(targets):
        raise ValueError("Missing story archive data")
    skipped = {q for q in prompts if any(q.endswith(a) for a in avoid)}
    counts["wp_removed_hanna_rows"] = sum(q in skipped for q in prompts)
    seen = set()
    for j in sorted(range(len(prompts)), key=lambda i: uid("wp-extra", i)):
        key = prompts[j]
        if not key or key in seen or key in skipped:
            continue
        pars = [detokenize(t) for t in targets[j].split("<newline>")]
        pieces = list(candidates(pars, "en"))
        if not pieces:
            continue
        index, ctx, answer = min(pieces, key=lambda r: uid("wp-extra-piece", j, r[0]))
        if not eligible(ctx, answer):
            continue
        seen.add(key)
        yield row(
            "fiction",
            "wp2018",
            f"{j}.{index}",
            "wp-extra:" + key,
            answer,
            year=2018,
            lang="en",
            split="external",
            context=ctx,
            task="continue",
        )
        if len(seen) == 750:
            break


def database():
    db = defaultdict(dict)
    for k in ("hotel", "attraction", "restaurant"):
        for name, v in json.loads((ROOT / (k + "_db.json")).read_text(encoding="utf-8")):
            field = v["领域"]
            if name in db[field]:
                raise ValueError("Ambiguous catalog entry")
            db[field][name] = v
    return db


def history(items):
    # Only the preceding utterances, never future state, worker identity or a phone number.
    lines = []
    for t in items:
        text = clean(t["content"])
        text = re.sub(r"\d(?:[\d-]|\s){6,}\d", "〔已隐去〕", text)
        lines.append(("顾客" if t["role"] == "usr" else "客服") + "：" + text)
    return "\n".join(lines)


def card(info, slot, value):
    v = {"类别": info["领域"], "名称": info["名称"]}
    for key in (
        "酒店类型",
        "人均消费",
        "门票",
        "价格",
        "评分",
        "游玩时间",
        "营业时间",
        "推荐菜",
        "周边景点",
        "周边餐馆",
        "周边酒店",
    ):
        val = value if key == slot else info.get(key)
        if val is not None:
            v[key] = val[:4] if isinstance(val, list) else val
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def dialogue_prompt(context, data):
    return (
        "你是中文旅行咨询客服。结合历史对话，回答顾客最后的问题。"
        "一律以本轮资料卡为准，数字可能调整，未提供的信息请说明无法确认，不要猜测。"
        "金额单位为元，数值请用阿拉伯数字。只输出一条自然简短的回复，尽量在80字以内，不要加说话人标签。\n"
        f"对话如下\n{context}\n本轮资料卡\n{data}"
    )


def conversations(counts, parts=("test", "val")):
    db = database()
    values = defaultdict(set)
    for dm, data in db.items():
        for v in data.values():
            for field in FIELDS:
                if isinstance(v.get(field), (float, int)):
                    values[dm, field].add(v[field])
    for part in parts:
        with ZipFile(ROOT / (part + ".json.zip")) as z:
            archive = json.loads(z.read(part + ".json"))
        counts["sessions"] += len(archive)
        for key, v in sorted(archive.items()):
            ts = v["messages"]
            for j in range(1, len(ts), 2):
                if ts[j]["role"] != "sys" or ts[j - 1]["role"] != "usr":
                    raise ValueError("Unexpected turn-taking")
                asks = [(a[1], a[2]) for a in ts[j - 1]["dialog_act"] if a[0] == "Request"]
                slots = [(d, f) for d, f in asks if f in FIELDS]
                if not slots:
                    continue
                counts["numeric_turns"] += 1
                if any(f == "电话" for d, f in asks):
                    counts["phone_request"] += 1
                    continue
                answer = clean(ts[j]["content"])
                hist = history(ts[max(0, j - 7) : j])
                if not eligible(hist, answer) or re.search(r"\d{7}", answer):
                    counts["out_of_scope"] += 1
                    continue
                valid = []
                for dm, slot in slots:
                    before = ts[j]["sys_state_init"][dm]
                    results = before["selectedResults"]
                    if len(results) != 1 or results[0] not in hist:
                        continue
                    venue = results[0]
                    info = db[dm].get(venue)
                    if info and isinstance(info.get(slot), (int, float)):
                        valid.append((dm, slot, venue))
                if not valid:
                    counts["unresolved"] += 1
                    continue
                dm, slot, venue = min(valid, key=lambda a: uid("asked", part, key, j, a))
                info = db[dm][venue]
                target = info[slot]
                original = card(info, slot, target)
                missing = card(info, slot, None)
                if not eligible(original):
                    counts["card_scope"] += 1
                    continue
                session = uid("crosswoz", part, key)
                printed = set(number(hist + missing))
                choices = values[dm, slot] - printed - {target}
                alternate = min(choices, key=lambda v: uid("replace", session, j, v)) if choices else None
                cards = {"native": original}
                if alternate is not None:
                    cards.update(changed=card(info, slot, alternate), absent=missing)
                if max(len(dialogue_prompt(hist, z)) for z in cards.values()) > 1050:
                    counts["budget"] += 1
                    continue
                yield row(
                    "context-recall",
                    DIALOG,
                    f"{part}:{key}:{j}",
                    ["cross-staff", v["sys-usr"][0]],
                    answer,
                    year=2020,
                    lang="zh",
                    split="external",
                    task="travel",
                    context=hist,
                    cards=cards,
                    page=session,
                    field=slot,
                    target=target,
                    alternate=alternate,
                    history_mentions_target=includes(hist, target, slot),
                    explicit=venue in ts[j - 1]["content"],
                    multiple=len(asks) > 1,
                )


def prepare():
    import itertools

    seen = {fingerprint(v) for v in originals()}
    rejected = Counter()
    selected = []
    counts = Counter()
    repeated_turns = []
    for r in itertools.chain(books(), conversations(counts), stories(counts)):
        code = fingerprint(r["human"])
        if not code or code in seen:
            rejected[r["source"]] += 1
            if r["source"] == DIALOG:
                repeated_turns.append(dict(r, factual_only=True))
            continue
        seen.add(code)
        selected.append(r)
    selected.sort(key=lambda a: a["case"])
    if len(set(q["case"] for q in selected)) != len(selected):
        raise ValueError("Duplicate new task")
    summaries = {}
    for source in ARCHIVES:
        subset = [r for r in selected if r["source"] == source]
        summaries[source] = dict(
            n=len(subset),
            groups=len({r["group"] for r in subset}),
            pages=len({r.get("page", r["group"]) for r in subset}),
            short=sum(len(TOKEN.findall(r["human"])) < 10 for r in subset),
            duplicate_or_empty=rejected[source],
        )
    counts["repeat_factual_only"] = len(repeated_turns)
    write(TASKS, selected + sorted(repeated_turns, key=lambda r: r["case"]))
    tasks = list(jobs())
    results = dict(sources=summaries, checks=dict(counts), private_inputs=sha256(TASKS), prompts=len(tasks))
    save_json(RESULTS / "text-transfer" / "inputs.json", results)
    print(results, flush=True)


def jobs():
    for r in read(TASKS):
        if r["source"] != DIALOG:
            yield r
        else:
            for kind, record in sorted(r["cards"].items()):
                yield {
                    **r,
                    "case": variant(r["case"], kind),
                    "instruction": dialogue_prompt(r["context"], record),
                    "sample_seed": r["case"],
                    "max_tokens": 128,
                }


def variant(case, kind):
    return case if kind == "native" else uid("card-turn", kind, case)


if __name__ == "__main__":
    prepare()
