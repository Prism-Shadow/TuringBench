"""Import self-authored Codex session outputs without sending article sources to a writer."""

import argparse
import json
import re
import sys
from datetime import datetime, timezone

from core import (
    CODEX,
    DATA,
    TASKS,
    append,
    dump,
    index,
    load,
    normalize,
    require,
    sha,
    size,
    uid,
)

DIRECT = DATA / "astra_session.jsonl"
RULES = (
    "Write a new, independent piece for the given topic in the specified language and genre. "
    "Use plain paragraphs only, with no title, author, references, process notes or markdown markup. "
    "Respect approximate length in Han characters or English words. For 'opening', write the opening "
    "of a story with a developed scene. For 'prose', give the main expository body. "
    "The short topic hints might be imperfect. Use independent judgment. Do not reconstruct a source."
)


def cards():
    tasks = index(TASKS)
    return {
        i: tasks.get(sid)
        for i, sid in enumerate(sorted(load(DATA / "astra_plan.json"), key=lambda k: uid("display", k)), 1)
    }


def import_text(items):
    jobs = cards()
    existing = index(DIRECT, "source_id") if DIRECT.exists() else {}
    added = []
    for num, original in items.items():
        task = jobs[int(num)]
        require(task is not None, "brief missing")
        sid = task["id"]
        text = normalize(original)
        if sid in existing:
            require(existing[sid]["raw"] == original, "An output has already been recorded")
            continue
        units = size(text, task["lang"])
        ratio = units / task["target"]
        require(
            0.55 <= ratio <= 1.6
            and text.count("\n\n") >= 2
            and not re.search(r"<\||<think>|https?://", text),
            f"{num} size {units}, target {task['target']}",
        )
        added.append(
            dict(
                id=uid("codex-session-v1", sid),
                source_id=sid,
                card=task,
                model=CODEX,
                channel="codex-session",
                model_basis="Host session metadata. Not an API-signed receipt.",
                imported_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                instructions=RULES,
                task_sha256=sha(dump(task)),
                raw=original,
                raw_sha256=sha(original),
                text=text,
                text_sha256=sha(text),
                units=units,
                batch_index=int(num),
            )
        )
        print(num, units, task["target"], round(ratio, 2))
    for row in added:
        append(DIRECT, row)
    print("session outputs", len(existing) + len(added))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--record",
        action="store_true",
        help="Read a JSON object mapping displayed indices to session outputs on stdin",
    )
    args = p.parse_args()
    if args.record:
        import_text(json.loads(sys.stdin.buffer.read().decode("utf-8-sig")))
    else:
        print(RULES)
        completed = set(index(DIRECT, "source_id")) if DIRECT.exists() else set()
        for num, task in cards().items():
            if task is not None and task["id"] not in completed:
                print(num, task["domain"], task["scope"], task["target"], task["topic"])


if __name__ == "__main__":
    main()
