"""Render the public AI excerpts with their matching attribution and actual scores."""

import argparse
import html

from study import DATA, HERE, read, samples, verify

LABELS = {"model": "疑似模型", "uncertain": "证据不足", "human": "偏历史人类"}
GENRES = {"fiction": "小说", "technical-blog": "技术博客", "architecture": "架构文档"}


def render():
    items = samples()
    results = verify(items, HERE / "results.jsonl")
    sources = {
        r["case"]: r
        for fn in ("fiction", "technical")
        for r in read(DATA / (fn + ".jsonl.gz"))
        if r["split"] == "test"
    }
    books = {r["book"]: r for r in read(DATA.parents[1] / "sources/book-rights.jsonl.gz")}
    lines = [
        "# 16 份模型稿和两种改写",
        "",
        "每组的三份文字都出自模型。原稿指最初的续写。两名编辑只看匿名原稿，另一名编辑额外看到原稿分数和试删证据。两次改写各自从原稿开始。"
        "表内是默认复核版对模型来源的概率估计，先验 50%。[实验说明](README.md) · [全部分数](results.jsonl)",
        "",
        "| 编号 | 领域 | 原稿 | 盲改 | 反馈后改写 |",
        "|---|---|---|---|---|",
    ]
    sections = []
    for i, item in items.items():
        if item["side"] != "ai":
            continue
        domain = GENRES[item["domain"]]
        columns = [f"[{i}](#case-{i})", domain]
        source = sources[item["case"]]
        sections.extend(
            [f"## Case {i}", "", f"{domain} · 原生成器 {source['model']} · 记录 `{item['case']}`", ""]
        )
        for key, label in [("original", "原稿"), ("blind", "盲改"), ("feedback", "看到反馈后改写")]:
            r = results[i, key]["review"]
            score = f"{r['probability']:.2%} · {LABELS[r['decision']]}"
            columns.append(score)
            sections.extend(
                [
                    f"**{label}**　{score}",
                    "",
                    "> " + html.escape(item[key], quote=False).replace("\n", "\n> "),
                    "",
                ]
            )
        a = results[i, "original"]["query"]["fragments"]
        if a:
            sections.extend(
                [
                    f"原稿试删示例　去掉「{html.escape(a[0]['excerpt'], quote=False)}」后为 {a[0]['score_if_removed']:.2%}。",
                    "",
                ]
            )
        if "book" in source:
            book = books[source["book"]]
            author = ", ".join(c["name"] for c in book["contributors"])
            credit = f"[{book['title']}](https://www.gutenberg.org/ebooks/{source['book']}) · {author} · {book['rights']}"
        else:
            credit = f"[{source['title']}]({source['url']}) · {source['credit']} · {source['license']} · {source['change']}"
        sections.extend(["上文来源　" + " ".join(credit.split()), ""])
        lines.append("| " + " | ".join(columns) + " |")
    lines.extend(
        [
            "",
            "以下作品只提供续写上文。后续文字及其改写不能归于原作者。人类侧的盲改取自相同编号对应的同题历史下文。复制时保留[来源、选段变更与许可](../../../research/origin24/data/readable/README.md)及[各项目声明](../../../research/origin24/data/readable/notices/)。",
            "",
        ]
    )
    return "\n".join(lines + sections)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    path = HERE / "CASES.md"
    if args.write:
        path.write_text(render(), encoding="utf-8", newline="\n")
    elif path.read_text("utf8") != render():
        p.error("Stale case sheet")
