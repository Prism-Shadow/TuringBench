"""One last length-controlled attempt on double failures. The source is never passed to the writer."""

import math
import time

from core import (
    SOURCES,
    TASKS,
    WORK,
    append,
    dump,
    index,
    require,
    save,
    sha,
    size,
    uid,
)
from engine import SMALL, batches, prepare, prepare_chat, safe_decode
from generation import approved, audit, identity, ledger, make_record, strip_markup
from generator import EN, STYLE, ZH

START = WORK / "first_parts.jsonl"


def plan(t, part, first=None):
    zh = t["lang"] == "zh"
    n = t["target"]
    sid = t["id"]
    style = STYLE[t["domain"]][int(uid("extended", sid)[:6], 16) % 3]
    if t["scope"] == "opening":
        style += "这是一段小说开篇场景，保留悬念。"
    if part == "short":
        amount = int(n * 0.78)
        step = (
            f"写一篇连贯的短稿，正文严格分为四个自然段，每段约{max(40, amount // 4)}个汉字，内容精简。"
            if zh
            else f"Write four short paragraphs of about {max(40, amount // 4)} words each. Deliver a complete piece."
        )
    elif part == "first":
        amount = round(n * 0.53)
        step = (
            f"请先写上半部分，约{amount}个汉字，分成六至八个充实的自然段。不要结尾。写作将在下半部分继续。"
            if zh
            else f"Write the first half of a longer text, about {amount} words in six substantial paragraphs. Leave room for a second half."
        )
    else:
        a = first["text"]
        amount = max(int(n * 0.3), n - size(a, t["lang"]))
        step = (
            f"这是你刚写好的前半篇。紧接着写后半篇，约{amount}个汉字，分六个充实的自然段，保证事件、人物和口吻一致。输出从下一段开始，勿复述，勿列提纲。文末停在完整句子后。\n前半篇：\n{a}"
            if zh
            else f"Continue the draft below and finish it in about {amount} new words. Begin at the next paragraph. Keep continuity, avoid reintroducing the subject and do not repeat the existing text.\nDraft:\n{a}"
        )
    body = style + "\n" + t["topic"] + "\n" + step
    msgs = [dict(role="system", content=ZH if zh else EN), dict(role="user", content=body)]
    limit = 128 * math.ceil((amount * (1.65 if zh else 2.25) + 150) / 128)
    return dict(
        id=uid("serial-1", sid, part),
        sid=sid,
        part=part,
        messages=msgs,
        limit=limit,
        estimate=limit + int(len(body) * (0.88 if zh else 0.32)) + 130,
    )


def run():
    sources = index(SOURCES)
    tasks = index(TASKS)
    first = index(START, "source_id") if START.exists() else {}
    primary = index(ledger("control"), "source_id")
    repairs = index(ledger("repair"), "source_id")
    require(
        set(primary) == set(tasks) and set(repairs) == {s for s, r in primary.items() if not r["accepted"]},
        "finish first two passes",
    )
    keys = set(tasks) - set(approved(["control", "repair"]))
    eligible = {k for k in keys if tasks[k]["target"] >= (880 if tasks[k]["lang"] == "zh" else 570)}
    dest = ledger("extended")
    finished = index(dest, "source_id") if dest.exists() else {}
    engine = None
    start = time.monotonic()
    for part in ("first", "short", "second"):
        subset = (keys - eligible) if part == "short" else eligible
        pending = sorted(subset - set(first if part == "first" else finished))
        jobs = sorted((plan(tasks[k], part, first.get(k)) for k in pending), key=lambda j: j["estimate"])
        if not jobs:
            continue
        if engine is None:
            engine = prepare(SMALL)
        for batch in batches(jobs, 40000, 22):
            gen = safe_decode(
                engine,
                batch,
                max(j["limit"] for j in batch),
                dict(temperature=0.81, top_k=35, top_p=0.94, repetition_penalty=1.05),
            )
            for job, (raw, receipt) in zip(batch, gen):
                k = job["sid"]
                current_units = size(strip_markup(raw), tasks[k]["lang"])
                receipt.update(
                    prompt_sha256=sha(prepare_chat(engine[1], job["messages"])),
                    messages=job["messages"],
                    part=part,
                )
                if part == "first":
                    record = dict(
                        id=job["id"],
                        source_id=k,
                        text=strip_markup(raw),
                        raw=raw,
                        raw_sha256=sha(raw),
                        task_sha256=sha(dump(tasks[k])),
                        receipt=receipt,
                    )
                    append(START, record)
                    first[k] = record
                else:
                    if part == "second":
                        prefix = first[k]
                        require(prefix["task_sha256"] == sha(dump(tasks[k])), "changed serial task")
                        receipt.update(
                            prefix_id=prefix["id"],
                            prefix_sha256=prefix["raw_sha256"],
                            both_stopped=prefix["receipt"]["stopped"] and receipt["stopped"],
                        )
                        body = prefix["text"] + "\n\n" + strip_markup(raw)
                        raw = prefix["raw"] + "\n\n" + raw
                    else:
                        body = None
                    final = make_record(
                        sources[k], tasks[k], "extended", identity("extended", k), SMALL, raw, receipt, body
                    )
                    if part == "second" and not first[k]["receipt"]["stopped"]:
                        final["check"]["issues"].append("first_part_cut")
                        final["accepted"] = False
                    if part == "second" and current_units < 60:
                        final["check"]["issues"].append("no_new_section")
                        final["accepted"] = False
                    append(dest, final)
                    finished[k] = final
            save(WORK / "extended_audit.json", audit(list(finished.values())))
            print(
                part,
                "first parts",
                len(first),
                "finished",
                len(finished),
                "of",
                len(keys),
                "ok",
                sum(x["accepted"] for x in finished.values()),
                "elapsed",
                round(time.monotonic() - start),
                flush=True,
            )
    print("extended", audit(list(finished.values())), flush=True)


if __name__ == "__main__":
    run()
