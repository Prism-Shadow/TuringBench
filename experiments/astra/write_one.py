"""Offline one-off writer. Optional editorial revision and frozen Qwen3 verification."""

import argparse
import contextlib
import sys
from difflib import SequenceMatcher

from core import LOCALES, canon, dump, load, normalize, require, sha, size, uid
from engine import SMALL, prepare, safe_decode
from generation import diagnostics, strip_markup
from generator import SAMPLING, job, prompt


def make_task(topic, domain, units, seed):
    require(domain in LOCALES, "unknown genre")
    lang = domain[:2]
    require(
        15 <= len(topic.strip()) <= 450 and "<|" not in topic,
        "题材需要 15 至 450 个字符，请勿包含模型控制标记。",
    )
    require((360 <= units <= 2300 if lang == "zh" else 240 <= units <= 1250), "请选择与该批材料相近的篇幅。")
    return dict(
        id=uid("demo", topic, domain, units, seed),
        lang=lang,
        domain=domain,
        genre=LOCALES[domain],
        scope="article" if lang == "zh" and domain != "zh-tutorial" else "prose",
        target=units,
        units="汉字" if lang == "zh" else "words",
        topic=normalize(topic),
    )


def candidate(engine, task, i, prior, suggestions, retry=0):
    stage = "revision" if i else "control"
    request = job(task, "control")
    messages = prompt(task, stage, prior, suggestions)
    if retry:
        zh = task["lang"] == "zh"
        # A small model may transcribe its entire earlier answer. Use a single short
        # extract on retry, keeping the topic and the two independent editor notes.
        messages = prompt(task, stage)
        header = ("\n编辑意见：" if zh else "\nEditor's notes: ") + " ".join(suggestions or [])
        if retry == 1:
            excerpt = prior[: 100 if zh else 220]
            extra = (
                f"\n上稿片段供核对题意：{excerpt}\n从不同的切入点重新写全文。"
                if zh
                else f"\nExcerpt for context: {excerpt}\nRebuild the article with a fresh opening."
            )
        else:
            extra = "\n围绕核心题材从头构思，给出成稿。" if zh else "\nDevelop a new draft on this topic."
        messages[-1]["content"] += header + extra
    request.update(
        id=uid(task["id"], i, "editor-retry", retry) if retry else uid(task["id"], i), messages=messages
    )
    temperature, top_p = SAMPLING[stage]
    [(raw, receipt)] = safe_decode(
        engine,
        [request],
        request["limit"],
        dict(temperature=temperature, top_p=top_p, top_k=35, repetition_penalty=1.055),
    )
    body = strip_markup(raw)
    gate = diagnostics(
        body, {"lang": task["lang"], "domain": task["domain"], "units": task["target"], "text": ""}
    )
    if not receipt["stopped"]:
        gate["issues"].append("token_limit")
    similarity = SequenceMatcher(None, canon(prior), canon(body), autojunk=False).ratio() if prior else None
    if similarity is not None and similarity >= 0.95:
        gate["issues"].append("near_copy_of_prior")
    meta = dict(
        retry=retry,
        seed=receipt["seed"],
        revision=receipt["revision"],
        input_sha256=sha(dump(request["messages"])),
        text_sha256=sha(body),
        quality=gate,
        similarity_to_prior=similarity,
        strategy=("full_draft" if i else "topic_only")
        if not retry
        else ("excerpt" if retry == 1 else "fresh"),
    )
    return body, meta


def compose(task, edits=0, score=False):
    """The batch study uses OOF feedback. Fresh text can also be checked by the final adapter."""
    with contextlib.redirect_stdout(sys.stderr):
        engine = prepare(SMALL)
    out = []
    prior = ""
    suggestions = None
    if score or edits:
        from core import hash_file
        from critic import critique
        from discriminator import article, make_result
        from evidence import extract
        from model import ADAPTER, CALIBRATION, free_decode, open_adapter, predict
        from supervision import REFERENCES

        cal = load(CALIBRATION)
        require(
            cal["weights_sha256"] == hash_file(ADAPTER / "adapter_model.safetensors")
            and cal["reference_sha256"] == hash_file(REFERENCES),
            "Adapter and references do not match",
        )
        models = load(REFERENCES)
        detector, tok = open_adapter()
    for i in range(edits + 1):
        attempts = []
        for retry in range(3 if i else 1):
            body, meta = candidate(engine, task, i, prior, suggestions, retry)
            attempts.append(meta)
            if not meta["quality"]["issues"]:
                break
        row = dict(
            round=i,
            model=SMALL,
            **meta,
            attempts=attempts,
            text=body,
            units=size(body, task["lang"]),
            feedback_used=suggestions or [],
        )
        if edits or score:
            try:
                blind = article(body, tok, models)
            except ValueError as error:
                row["error"] = str(error)
                out.append(row)
                break
            margin = predict(detector, tok, [blind])[blind["id"]]
            decoded = free_decode(detector, tok, [blind])[blind["id"]]
            row["review"] = make_result(blind, blind["spans"], cal["full"], margin, decoded)
            measures, _ = extract(body, blind["lang"])
            suggestions, factors = critique(blind, measures, models[blind["lang"]])
            row["editorial_signals"] = factors
        out.append(row)
        prior = body
    return dict(card=task, generated_by=SMALL, records=out)


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=tuple(LOCALES), default="zh-essay")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--units", type=int, default=650)
    parser.add_argument("--edits", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--seed", type=int, default=602024)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = compose(make_task(args.topic, args.domain, args.units, args.seed), args.edits, args.score)
    if args.json:
        print(dump(result))
    else:
        for part in result["records"]:
            print(
                "模型", part["model"], "第", part["round"] + 1, "稿", part["units"], result["card"]["units"]
            )
            if part["feedback_used"]:
                if part["retry"]:
                    print(f"旧稿重复或未通过基本检查，已重试 {part['retry']} 次。请核对事实是否保留。")
                print("\n".join(part["feedback_used"]))
            print(part["text"])
            if part["quality"]["issues"]:
                print("待检问题", ", ".join(part["quality"]["issues"]))
            if "review" in part:
                review = part["review"]
                print(f"\n模型稿概率 {review['p_display']}，{review['decision']}")
                print(review["analysis"])
                print(review["source"])
            if "error" in part:
                print(part["error"])


if __name__ == "__main__":
    cli()
