"""Generate a control, a retry, a training-only revision, or a generator holdout."""

import argparse
import math
import time

from core import (
    SOURCES,
    TASKS,
    WORK,
    append,
    dump,
    index,
    read,
    require,
    save,
    sha,
    uid,
)
from engine import SMALL, batches, prepare, prepare_chat, safe_decode
from generation import (
    CONTROLS,
    PHASES,
    RETRY,
    approved,
    audit,
    eligible,
    feedback_input,
    identity,
    ledger,
    make_record,
)

ZH = (
    "请直接交付一篇可以独立阅读的中文稿件。只输出自然分段的正文。不要标题、署名、小标题、编号、列表、网址、格式标记、代码块、写作说明或对话提示。"
    "题材词组可能不准确，抓住合适的主线，独立构思。不要提到题卡、篇幅或写作过程。"
)
EN = (
    "Write original prose in English for publication. Give the article body in plain paragraphs. "
    "Omit title, headings, byline, markup, lists, URLs, code blocks, and meta-commentary. "
    "Build a coherent piece around the subject. Some hints may be inaccurate. Use independent judgment. "
    "Do not mention the assignment, target length, or writing process."
)
STYLE = {
    "zh-essay": (
        "以散文记下一段亲历，写出人和地方。",
        "写一篇随笔，围绕一件小事展开。",
        "用第一人称写一篇可刊于报纸副刊的记叙散文。",
    ),
    "zh-fiction": (
        "写一篇短篇小说。",
        "从人物的一次交谈切入，写短篇小说。",
        "选择一个人物视角，写短篇小说。",
    ),
    "zh-tutorial": (
        "为有编程基础的学生写算法教程。",
        "在算法教材中用一个算例讲清原理和限制。",
        "以指导竞赛练习的口吻讲解算法和适用条件。",
    ),
    "en-blog": (
        "Write an engineering blog post for practicing developers.",
        "Write a personal post for an open source project blog.",
        "Write a technical blog article for the users of a programming language.",
    ),
    "en-proposal": (
        "Propose a concrete design change for a programming language or its tools.",
        "Draft a language design proposal for an audience of implementers.",
        "Write an engineering proposal that includes a use case and a tradeoff.",
    ),
}
SAMPLING = {
    "control": (0.82, 0.93),
    "repair": (0.71, 0.9),
    "revision": (0.8, 0.94),
    "transfer": (0.78, 0.92),
    "alternate": (0.68, 0.91),
}


def prompt(t, phase="control", prior="", feedback=None):
    zh = t["lang"] == "zh"
    n = t["target"]
    index_style = int(uid(t["id"], phase)[:5], 16) % 3
    style = STYLE[t["domain"]][index_style]
    if t["scope"] == "opening":
        style += "给出小说开篇的一段完整场景，结尾允许留有悬念。"
    retry = phase in RETRY
    paragraphs = max(4, round(n / (126 if zh else 82)))
    topic = t["topic"]
    if zh:
        body = f"{style}\n题材范围：{topic}\n篇幅约{n}个汉字。可以写{paragraphs}个自然段，每段充分展开。"
        if retry:
            body += f"请给出完整正文，篇幅控制在{int(0.8 * n)}至{int(1.2 * n)}字之间。"
        if feedback:
            body += (
                "\n根据下列编辑意见独立重写，保留题材和篇幅，直接交稿。\n编辑意见："
                + " ".join(feedback)
                + "\n待改稿：\n"
                + prior
            )
    else:
        body = (
            f"{style}\nSubject hints: {topic}\nAim for {n} words in about {paragraphs} developed paragraphs."
        )
        if retry:
            body += f" Give a finished manuscript of {int(0.8 * n)} to {int(1.2 * n)} words."
        if feedback:
            body += (
                "\nRewrite the draft in the light of this editorial feedback, preserving subject and length. Return only the revised piece.\nFeedback: "
                + " ".join(feedback)
                + "\nDraft:\n"
                + prior
            )
    return [dict(role="system", content=ZH if zh else EN), dict(role="user", content=body)]


def job(t, phase, feedback=None, prior=None):
    sid = t["id"]
    old = prior[sid] if prior else None
    critique = feedback[sid] if feedback else None
    if old:
        require(
            old["id"] == critique["parent_id"] and old["text_sha256"] == critique["parent_sha256"],
            "Invalid revision parent",
        )
    messages = prompt(t, phase, old["text"] if old else "", critique["suggestions"] if critique else None)
    n = t["target"]
    limit = int(math.ceil((n * (1.74 if t["lang"] == "zh" else 2.42) + 128) / 128) * 128)
    return dict(
        id=identity(phase, sid),
        source_id=sid,
        messages=messages,
        limit=limit,
        parent_id=old["id"] if old else None,
        critique_id=critique["id"] if critique else None,
        estimate=limit + 230 + int(len(old["text"]) * (0.99 if t["lang"] == "zh" else 0.32))
        if old
        else limit + 230,
    )


def run(phases, limit=0):
    rows = index(SOURCES)
    tasks = index(TASKS)
    engine = None
    require(len({PHASES[q] for q in phases}) == 1, "run each local model separately")
    for phase in phases:
        name = PHASES[phase]
        path = ledger(phase)
        existing = list(read(path)) if path.exists() else []
        done = {r["source_id"] for r in existing}
        require(len(existing) == len(done), "duplicate request")
        require(
            all(x["task_sha256"] == sha(dump(tasks[x["source_id"]])) for x in existing), "task card changed"
        )
        keys = eligible(phase, rows, tasks) - done
        feedback = index(feedback_input(), "source_id") if phase == "revision" else None
        previous = approved(CONTROLS) if feedback else None
        jobs = sorted(
            (job(tasks[k], phase, feedback, previous) for k in keys),
            key=lambda j: (j["estimate"], uid("order", j["source_id"])),
        )
        if limit:
            jobs = jobs[:limit]
        if not jobs:
            print(phase, "no further jobs", len(done), flush=True)
            continue
        if engine is None:
            engine = prepare(name)
        start = time.monotonic()
        temperature, top_p = SAMPLING[phase]
        sample = dict(temperature=temperature, top_p=top_p, top_k=35, repetition_penalty=1.055)
        budget, cap = (48500, 32) if name == SMALL else (9300, 9)
        print(phase, len(jobs), "remaining", flush=True)
        generated = 0
        for b, batch in enumerate(batches(jobs, budget, cap)):
            results = safe_decode(engine, batch, max(j["limit"] for j in batch), sample)
            for j, (text, rec) in zip(batch, results):
                sid = j["source_id"]
                rec.update(
                    messages=j["messages"],
                    prompt_sha256=sha(prepare_chat(engine[1], j["messages"])),
                    parent_id=j["parent_id"],
                    critique_id=j["critique_id"],
                )
                row = make_record(rows[sid], tasks[sid], phase, j["id"], name, text, rec)
                append(path, row)
                existing.append(row)
                generated += rec["output_tokens"]
            elapsed = time.monotonic() - start
            info = audit(existing)
            save(WORK / f"{phase}_audit.json", info)
            print(
                phase,
                b + 1,
                "total",
                info["total"],
                "ok",
                info["accepted"],
                "new",
                generated,
                "tok/s",
                round(generated / elapsed, 1),
                "sec",
                round(elapsed),
                flush=True,
            )
        print(phase, audit(existing), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phases", nargs="+", choices=tuple(PHASES))
    parser.add_argument("--limit", type=int, default=0)
    opt = parser.parse_args()
    run(opt.phases, opt.limit)
