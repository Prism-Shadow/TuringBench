"""Prepare an offline, label-free style ballot or tabulate a completed ballot locally."""

import argparse
import html
import json
from collections import Counter
from pathlib import Path

from study import DATA, HERE, digest, read, samples

VERSION = "editing-v1"


def candidates(row):
    return {digest(row[k])[:20]: row[k] for k in ("original", "feedback")}


def tasks():
    return {digest("trial/" + i)[:16]: r for i, r in samples().items() if r["side"] == "ai"}


def build():
    labels = {"fiction": "小说", "technical-blog": "技术博客", "architecture": "架构文档"}
    questions = []
    for token, row in sorted(tasks().items()):
        versions = [{"key": k, "body": v} for k, v in sorted(candidates(row).items())]
        questions.append(dict(token=token, domain=labels[row["domain"]], versions=versions))
    # No roles, scores or answer key in the exported page.
    payload = json.dumps(
        dict(version=VERSION, questions=questions), ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return (
        (HERE / "ballot.template.html")
        .read_text("utf8")
        .replace("<!--DATA-->", payload)
        .replace("<!--NOTES-->", notices())
    )


def notices():
    selected = {row["case"] for row in tasks().values()}
    books = {b["book"]: b for b in read(DATA.parents[1] / "sources/book-rights.jsonl.gz")}
    notes = []
    for fn in ("fiction", "technical"):
        for row in read(DATA / (fn + ".jsonl.gz")):
            if row["case"] not in selected:
                continue
            if fn == "fiction":
                book = books[row["book"]]
                credit = ", ".join(c["name"] for c in book["contributors"])
                notes.append(
                    f"{book['title']} · {credit} · {book['rights']} · https://www.gutenberg.org/ebooks/{row['book']}"
                )
            else:
                notes.append(" · ".join(str(row[k]) for k in ("title", "credit", "url", "license", "change")))
    for name in ("swift.txt", "rustblog.txt", "go.txt"):
        notes.append((DATA / "notices" / name).read_text("utf8"))
    notices_text = "\n\n".join(sorted(set(notes)))
    return html.escape("\n".join(line.rstrip() for line in notices_text.splitlines()))


def summarize(ballot):
    lookup = tasks()
    if ballot.get("version") != VERSION or len(ballot["ratings"]) != len(lookup):
        raise ValueError("Expected a complete ballot for this study")
    all_votes, match, info = Counter(), Counter(), Counter()
    for rating in ballot["ratings"]:
        row = lookup.pop(rating["token"])
        a, b = rating["order"]
        choice, quality = rating["choice"], rating["meaning"]
        if (
            {a, b} != candidates(row).keys()
            or choice not in ("A", "B", "tie", "skip")
            or quality not in ("same", "different", "unsure")
        ):
            raise ValueError("Invalid ballot entry")
        if choice in ("A", "B"):
            preferred = a if choice == "A" else b
            vote = "feedback" if digest(row["feedback"])[:20] == preferred else "original"
        else:
            vote = choice
        info[quality] += 1
        all_votes[vote] += 1
        if quality == "same":
            match[vote] += 1
    return dict(meaning=info, all=all_votes, equivalent_only=match)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ballot", type=Path, nargs="?")
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    if args.build and args.ballot:
        parser.error("Choose build or tabulate")
    if args.build:
        with args.build.open("x", encoding="utf8", newline="\n") as dest:
            dest.write(build())
    elif args.ballot:
        try:
            print(json.dumps(summarize(json.loads(args.ballot.read_text("utf-8-sig"))), indent=2))
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            parser.error(f"Invalid ballot: {exc}")
    elif (HERE / "blind.html").read_text("utf8") != build():
        parser.error("Stale ballot")
    else:
        print(len(tasks()), "pairs verified")
