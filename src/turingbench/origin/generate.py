"""Deterministic batches, local checkpoints only. No remote model code or chat API."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from .common import dump, read, uid
from .samples_text import clean

MODELS = {
    "q25": "Qwen/Qwen2.5-1.5B-Instruct",
    "q4": "Qwen/Qwen3-4B-Instruct-2507",
    "phi": "microsoft/Phi-4-mini-instruct",
}
TASKS = {
    "fiction": "Continue the fictional scene in the period, voice and point of view of the passage.",
    "personal-essay": "Continue this personal account in the same voice and era, as the writer.",
    "architecture": "Write the next paragraph of this engineering proposal. Continue the design discussion in the same context.",
    "technical-blog": "Write the next paragraph of this engineering blog in the same voice and period.",
    "irony": "Reply in context with a brief, ironic or sarcastic remark.",
    "sitcom": "Continue this situation comedy with a playful or surprised comeback.",
    "respond": "Respond as the other person in this everyday conversation. React to the experience they share.",
    "disagree": "Disagree, turn down the request or raise an objection as fits this conversation.",
}
TASKS_ZH = {
    "architecture": "按原文的技术语境续写一段算法与设计说明，沿用已有记号。",
    "fiction": "按节选的时代、语体和叙述视角续写小说，衔接当前场景。",
    "personal-essay": "延续节选的时代和口吻，以作者的视角再写一段生活随笔。",
    "technical-blog": "沿用原文的时代和口吻，续写科技博客的下一段。",
}


def generator_for(r):
    return "q25" if int(uid("generator", r["case"])[:8], 16) % 2 else "q4"


def prompt(r, alternate=False):
    """Match approximate length and register. Never put the reference answer in the prompt."""
    ctx, task, zh = r["context"], r["task"], r["lang"] == "zh"
    if task == "translate":
        return (
            "将下面的英文新闻译成自然准确的简体中文。只给译文，不附说明。\n"
            if not alternate
            else "作为新闻编辑，请忠实地将下面的英文内容本地化成中文，保留信息。直接交付译文。\n"
        ) + ctx, 224
    if task == "decision":
        return r["instruction"], 8
    if task == "open-qa":
        if zh:
            n = min(300, max(40, round(len(r["human"]) / 20) * 20))
            return f"请用约{n}字清楚地解答下面的问题，直接给出正文。\n{ctx}", int(1.4 * n) + 20
        n = min(200, max(20, round(len(r["human"].split()) / 10) * 10))
        return (
            f"Explain the answer to this question in everyday language. Aim for {n} words. Return only the answer.\n{ctx}",
            2 * n + 20,
        )
    if task in ("layout", "program"):
        return r["instruction"], r["max_tokens"]
    if zh:
        n = max(10, round(len(r["human"]) / 10) * 10)
        if task == "describe":
            ask = "依据这组服装属性写一段贴合商品的中文电商文案。"
            if alternate:
                ask = "你负责网店上新，根据商品资料写一段面向顾客的产品介绍。"
        elif task == "continue_chat":
            ask = f"接着下面的日常聊天，以{r['role']}的身份回复一句，注意话题和指代。"
        elif task == "social_zh":
            hint = {
                "banter": "注意玩笑和调侃的语境，顺着话题接话。",
                "disagreement": "根据实际语境表明态度，可以婉拒或提出不同意见。",
                "empathy": "结合对方的处境和情绪作出回应。",
            }[r["domain"]]
            ask = f"以{r['role']}的身份在这段聊天中自然回复一句。{hint}"
            if alternate:
                return (
                    f"对话片段如下。\n{ctx}\n请你扮演{r['role']}。{hint}写一条约{n}字的回复，只输出正文。",
                    max(48, int(1.45 * n) + 24),
                )
        else:
            ask = TASKS_ZH[r["domain"]]
        return f"{ask}约{n}字。只输出新写的正文，不要标题、说话人标签或说明。\n{ctx}", max(
            48, int(1.45 * n) + 24
        )
    words = len(r["human"].split())
    step = 4 if words < 28 else 10
    n = max(4, round(words / step) * step)
    if task == "continue":
        ask = TASKS[r["domain"]]
    else:
        ask = TASKS[task] + " Write just the next turn for speaker " + r["role"] + "."
    if alternate:
        ask = f"Context:\n{ctx}\nAssignment: {ask} Aim for {n} words. Return only the new passage, without a heading or speaker name."
    else:
        ask = f"{ask} About {n} words. Return only the new text. Omit speaker labels, headings and commentary.\n{ctx}"
    return ask, max(36, int(2.25 * n) + 20)


def normalize(output, task):
    text = output.strip()
    if task in {"irony", "sitcom", "respond", "disagree", "continue_chat"}:
        text = re.sub(r"^[A-Z]\s*[:：]\s*", "", text)
        text = re.split(r"\n\s*[A-Z]\s*[:：]", text)[0]
    return clean(text)


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = Path(os.getenv("TB_MODELS", "models")) / MODELS[name].split("/")[-1]
    tok = AutoTokenizer.from_pretrained(folder, padding_side="left", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", local_files_only=True
    ).eval()
    rev = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["sha"]
    return model, tok, rev


def batch_plan(jobs, name, tok, alternate):
    todo = []
    for r in jobs:
        p, n = prompt(r, alternate)
        msg = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        # Round up budgets to group similar work. All runs keep truncation markers in the private record.
        n = min(1280 if r["task"] in ("layout", "program") else 512, ((n + 15) // 16) * 16)
        todo.append((n, len(tok.encode(msg)), r["case"], msg, r["task"]))
    group, max_n = [], 0
    for item in sorted(todo):
        n, k = item[:2]
        limit = min(64, 33000 // (n + k)) if name == "q25" else min(32, 9750 // (n + k))
        if group and (len(group) >= max(1, limit) or max_n != n):
            yield group
            group = []
        group.append(item)
        max_n = n
    if group:
        yield group


def run(args):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class CacheGuard(StoppingCriteria):
        """Release idle CUDA blocks on long decodes, without changing the stop policy."""

        def __call__(self, input_ids, scores, **kwargs):
            if input_ids.shape[1] % 48 == 0:
                inactive = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                if inactive > 275_000_000:
                    torch.cuda.empty_cache()
            return False

    torch.set_num_threads(4)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    jobs = [
        r
        for r in read(args.input)
        if (not args.domain or r["domain"] in args.domain)
        and (not args.split or r["split"] in args.split)
        and (args.all or args.model == "phi" or generator_for(r) == args.model)
    ]
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        raise ValueError("No inputs after filtering")
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    seen = {r["case"] for r in read(out)} if out.exists() else set()
    if all(r["case"] in seen for r in jobs):
        print("Already complete", len(jobs))
        return
    model, tok, revision = load_model(args.model)
    alt = args.alternate or args.model == "phi"
    batches = list(batch_plan(jobs, args.model, tok, alt))
    print(
        "plan", len(jobs), len(batches), args.model, revision, Counter(r["domain"] for r in jobs), flush=True
    )
    start = last = time.perf_counter()
    total = num = clipped = 0
    completed = 0
    with torch.inference_mode(), out.open("a", encoding="utf-8", newline="\n") as fp:
        for bno, batch in enumerate(batches):
            if all(item[2] in seen for item in batch):
                continue
            if args.max_batches and completed >= args.max_batches:
                # Allow a launcher to restart the worker on memory-constrained GPUs.
                # Resume is by whole deterministic batch, never by independently resampling rows.
                print("checkpoint", bno, "of", len(batches), flush=True)
                raise SystemExit(75)
            seed = int(uid("sample", args.model, [x[2] for x in batch])[:8], 16)
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(seed)
            x = tok(
                [item[3] for item in batch], padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            max_tokens = batch[0][0]
            result = model.generate(
                **x,
                max_new_tokens=max_tokens,
                do_sample=True,
                top_p=0.92,
                top_k=50,
                temperature=0.80 if not alt else 0.72,
                repetition_penalty=1.0,
                stopping_criteria=StoppingCriteriaList([CacheGuard()]),
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            y = result[:, x.input_ids.shape[1] :].cpu()
            texts = tok.batch_decode(y, skip_special_tokens=True)
            end_tokens = model.generation_config.eos_token_id
            stops = {end_tokens} if isinstance(end_tokens, int) else set(end_tokens or [tok.eos_token_id])
            for pos, (item, result, ids) in enumerate(zip(batch, texts, y.tolist())):
                if item[2] in seen:
                    continue
                n = next((idx for idx, token in enumerate(ids) if token in stops), len(ids))
                clip = n == max_tokens
                entry = dict(
                    case=item[2],
                    model=args.model,
                    revision=revision,
                    prompt_hash=uid(item[3]),
                    alt=alt,
                    batch=seed,
                    slot=pos,
                    n_tokens=n,
                    max_tokens=max_tokens,
                    clipped=clip,
                    generated=normalize(result, item[4]),
                    raw=result,
                )
                fp.write(dump(entry) + "\n")
                seen.add(item[2])
                clipped += clip
                total += n
                num += 1
            fp.flush()
            completed += 1
            del x, result, y, texts
            now = time.perf_counter()
            if bno == 0 or now - last >= 30 or bno == len(batches) - 1:
                print(
                    f"batch {bno + 1}/{len(batches)} done {len(seen)} new {num} clipped {clipped} "
                    f"tok/s {total / (now - start):.1f} peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                    f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB elapsed {now - start:.1f}",
                    flush=True,
                )
                last = now


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("out")
    p.add_argument("--input", default="work/text-cases.jsonl.gz")
    p.add_argument("--split", nargs="+")
    p.add_argument("--domain", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-batches", type=int, help="Exit 75 after this many new batches. Rerun to resume.")
    p.add_argument("--all", action="store_true", help="Use this model on every selected case")
    p.add_argument("--alternate", action="store_true")
    run(p.parse_args())
