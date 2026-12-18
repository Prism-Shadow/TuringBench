"""Generate one held-out answer per historical task using pinned quantized models."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import DATA
from .challenge_files import FILES, MODELS
from .common import dump, read, uid
from .generate import normalize, prompt
from .join_text import HOLDOUT, cases
from .local_generation import REVISION, completion, server
from .programs import plain
from .qa import normalize_answer
from .samples_text import eligible
from .social_zh import tidy

OUTPUT = Path("work/challenge")


def jobs():
    from .catalog import DOMAINS
    from .writing import TEXT_DOMAINS

    target = {
        v["case"]: v["split"]
        for d in DOMAINS
        if d in TEXT_DOMAINS | {"python"}
        for v in read(DATA / f"{d}.jsonl.gz")
        if v["split"] in HOLDOUT
    }
    groups = [
        cases(),
        read("work/qa.jsonl.gz"),
        read("work/abstracts.jsonl.gz"),
        read("work/code-cases.jsonl.gz"),
    ]
    for rows in groups:
        for r in rows:
            if r["case"] not in target:
                continue
            if target.pop(r["case"]) != r["split"] or r["split"] not in HOLDOUT:
                raise ValueError("Training input in generator transfer")
            if not eligible(r["context"], r["human"], r.get("instruction", "")):
                raise ValueError("Unexpected material outside study scope")
            yield r
    if target:
        raise ValueError("Missing generator inputs")


def query(r):
    if r["task"] in ("extract", "travel", "catalogue", "revision", "movie", "arithmetic", "verse"):
        return r["instruction"], r["max_tokens"]
    if r["task"] == "layout":
        return prompt(r)
    if r["task"] == "abstract":
        n = min(300, max(50, round(len(r["human"].split()) / 10) * 10))
        text = (
            "Draft an academic abstract for the following paper title. "
            f"Use approximately {n} words. Return only the abstract.\n" + r["context"]
        )
        budget = 2 * n + 20
    else:
        text, budget = prompt(r)
    return text, min(512, 16 * ((budget + 15) // 16))


def request(r, m):
    msg, n = query(r)
    return completion(m, [{"role": "user", "content": msg}], n, r.get("sample_seed", r["case"]))


def fingerprint(r, name):
    return uid(REVISION, FILES[name]["sha256"], request(r, name))


def process(r, text):
    if r["task"] in ("layout", "extract", "movie", "arithmetic", "verse"):
        return text.strip()
    if r["task"] == "program":
        return plain(text)
    value = normalize(text, r["task"])
    if r["task"] == "open-qa":
        return normalize_answer(value)
    if r["source"].startswith("lccc"):
        return tidy(value)
    return value


def predict_one(chat, name, r):
    msg = request(r, name)
    raw = chat(msg)
    if "status" in raw:
        raise RuntimeError(f"Request {r['case']} failed with HTTP {raw['status']}")
    choice = raw["choices"][0]
    content = choice["message"].get("content") or ""
    non_answer = "<think>" in content or "</think>" in content
    if non_answer and r["task"] != "verse":
        raise RuntimeError("Unexpected non-answer tokens")
    # A tagged verse completion fails the format test. Never retain or extract its text.
    y = "" if non_answer else process(r, content)
    record = dict(
        case=r["case"],
        model=name,
        answer=y,
        request=fingerprint(r, name),
        clipped=choice["finish_reason"] == "length",
        tokens=raw["usage"]["completion_tokens"],
        input_tokens=raw["usage"]["prompt_tokens"],
    )
    if non_answer:
        record["non_answer"] = True
    return record


def read_existing(name, todo, folder=OUTPUT):
    path = folder / (name + ".jsonl")
    saved = {}
    if path.exists():
        for v in read(path):
            key = v["case"]
            if (
                key in saved
                or key not in todo
                or v["model"] != name
                or v["request"] != fingerprint(todo[key], name)
            ):
                raise ValueError("Unexpected, stale or repeated generation")
            saved[key] = v
    return saved


def smoke(chat, name):
    prompts = [
        "Reply with just the name of the season between spring and autumn.",
        "一盏灯亮起来了。请续写一句约十五字的中文小说，只输出正文。",
    ]
    for i, s in enumerate(prompts):
        response = chat(completion(name, [{"role": "user", "content": s}], 55, "dry" + str(i)))
        if not response.get("choices"):
            raise RuntimeError("Local generation smoke failed")
        ans = response["choices"][0]["message"]
        if not ans.get("content") or ans.get("reasoning_content"):
            raise RuntimeError("Expected a short answer only")
        print("smoke", i, repr(ans["content"][:65]), flush=True)


def run(opts):
    name = opts.model
    if opts.smoke:
        with server(name, 1, opts.cpu, opts.binary) as chat:
            smoke(chat, name)
        return
    if opts.graphics:
        from .graphic_inputs import jobs as graphics_jobs

        folder = OUTPUT / "graphics"
        source = graphics_jobs()
    elif getattr(opts, "verse", False):
        from .verse_archive import GENERATIONS
        from .verse_archive import jobs as verse_jobs

        folder = GENERATIONS
        source = verse_jobs()
    elif getattr(opts, "arithmetic", False):
        from .sum_archive import GENERATIONS
        from .sum_archive import jobs as arithmetic_jobs

        folder = GENERATIONS
        source = arithmetic_jobs()
    elif getattr(opts, "movie", False):
        from .movie_archive import GENERATIONS
        from .movie_archive import jobs as movie_jobs

        folder = GENERATIONS
        source = movie_jobs()
    elif opts.writers:
        from .writer_inputs import jobs as writer_jobs
        from .writer_source import GENERATIONS

        folder = GENERATIONS
        source = writer_jobs()
    elif opts.revisions:
        from .drafts import GENERATIONS
        from .drafts import jobs as revision_jobs

        folder = GENERATIONS
        source = revision_jobs()
    elif opts.catalogue:
        from .catalogue_inputs import GENERATIONS
        from .catalogue_inputs import jobs as catalogue_jobs

        folder = GENERATIONS
        source = catalogue_jobs()
    elif opts.service:
        from .service_inputs import GENERATIONS
        from .service_inputs import jobs as service_jobs

        folder = GENERATIONS
        source = service_jobs(name)
    elif opts.text_transfer:
        from .text_transfer import GENERATIONS
        from .text_transfer import jobs as transfer_jobs

        folder = GENERATIONS
        source = transfer_jobs()
    elif opts.grounded:
        from .grounded import jobs as grounded_jobs

        folder = OUTPUT / "grounded"
        source = grounded_jobs()
    else:
        folder = OUTPUT
        source = jobs()
    folder.mkdir(exist_ok=True, parents=True)
    todos = {r["case"]: r for r in source}
    saved = read_existing(name, todos, folder)
    pending = [r for k, r in todos.items() if k not in saved]
    pending.sort(key=lambda r: (query(r)[1], len(query(r)[0]), r["case"]))
    if opts.limit:
        pending = pending[: opts.limit]
    print(
        name, "saved", len(saved), "queued", len(pending), Counter(r["domain"] for r in pending), flush=True
    )
    if not pending:
        return
    with server(name, opts.slots, opts.cpu, opts.binary) as chat:
        with (
            (folder / (name + ".jsonl")).open("a", encoding="utf-8", newline="\n") as f,
            ThreadPoolExecutor(opts.slots) as pool,
        ):
            start = time.monotonic()
            tokens = empty = clipped = 0

            def task(r):
                return predict_one(chat, name, r)

            for j, out in enumerate(pool.map(task, pending), 1):
                f.write(dump(out) + "\n")
                f.flush()
                empty += int(not out["answer"])
                clipped += int(out["clipped"])
                tokens += out["tokens"]
                if j % 100 == 0 or j == len(pending) or j == 10:
                    t = time.monotonic() - start
                    print(
                        name,
                        j,
                        len(pending),
                        round(t, 2),
                        "tok/s",
                        round(tokens / t, 1),
                        "clipped",
                        clipped,
                        "empty",
                        empty,
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--binary")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--graphics", action="store_true", help="Separate static web and chart transfer tasks")
    mode.add_argument("--grounded", action="store_true", help="Separate reading and documentation study")
    mode.add_argument("--service", action="store_true", help="Out-of-sample service dialogue lengths")
    mode.add_argument("--catalogue", action="store_true", help="New product tables and color substitutions")
    mode.add_argument("--revisions", action="store_true", help="Revise held-out first submissions")
    mode.add_argument("--verse", action="store_true", help="Chinese seven-character verse completions")
    mode.add_argument("--arithmetic", action="store_true", help="Numerical answers and verifiable equations")
    mode.add_argument("--movie", action="store_true", help="Matched movie opinions with opposite ratings")
    mode.add_argument("--writers", action="store_true", help="Independent archived Chinese literature")
    mode.add_argument(
        "--text-transfer", action="store_true", help="Untouched historical prompts and counterfactual cards"
    )
    run(p.parse_args())
