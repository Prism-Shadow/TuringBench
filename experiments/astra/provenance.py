"""Verify all local inputs and writer outputs. This is not an external model attestation."""

from briefs import LEDGER, PLAN, brief_job
from core import (
    CODEX,
    DATA,
    SOURCES,
    TASKS,
    dump,
    hash_file,
    index,
    load,
    read,
    require,
    save,
    save_rows,
    sha,
)
from direct import DIRECT
from extend import START
from generation import (
    CONTROLS,
    audit,
    diagnostics,
    eligible,
    identity,
    ledger,
    session_records,
)
from generator import prompt


def verify(detailed=True):
    src = index(SOURCES)
    cards = index(TASKS)
    require(set(src) == set(cards), "Missing card")
    require(
        all(
            x["year"] < 2022 and x["asof"][:4] < "2022" and x["sha256"] == sha(x["text"])
            for x in src.values()
        ),
        "archive error",
    )
    history = index(LEDGER)
    for item in history.values():
        j = brief_job(src[item["source_id"]], item["attempt"])
        require(j["id"] == item["id"] and item["in_sha256"] == sha(dump(j["messages"])), "brief mismatch")
    writers = list(session_records(src, cards))
    picks = load(PLAN)
    require(set(picks) == set(index(DIRECT, "source_id")), "Session plan drift")
    require(len(writers) == 60 and all(x["model"] == CODEX for x in writers), "Session incomplete")
    stats = {"session": audit(writers)}
    first = index(START) if START.exists() else {}
    serial_tokens = sum(x["receipt"]["output_tokens"] for x in first.values())
    ledger_hashes = {}
    for stage in (*CONTROLS, "revision", "transfer", "alternate"):
        path = ledger(stage)
        if not path.exists():
            if detailed and stage != "extended":
                require(not eligible(stage, src, cards), f"{stage} missing")
            continue
        entries = index(path, "source_id")
        ledger_hashes[stage] = hash_file(path)
        if stage != "extended" and detailed:
            require(set(entries) == eligible(stage, src, cards), f"{stage} roster")
        if stage == "extended":
            require(
                set(entries) == {r["source_id"] for r in read(ledger("repair")) if not r["accepted"]},
                "invalid extra attempts",
            )
        for sid, r in entries.items():
            require(r["task_sha256"] == sha(dump(cards[sid])) and r["id"] == identity(stage, sid), "Bad task")
            require(sha(r["text"]) == r["text_sha256"] and sha(r["raw"]) == r["raw_sha256"], "Bad text")
            receipt = r["receipt"]
            require(receipt["model"] == r["model"] and r["phase"] == stage, "writer attribution")
            if stage in ("control", "repair", "transfer", "alternate"):
                require(receipt["messages"] == prompt(cards[sid], stage), "Unexpected writer inputs")
            if receipt.get("part") == "second":
                part = first[receipt["prefix_id"]]
                require(
                    part["raw_sha256"] == receipt["prefix_sha256"] == sha(part["raw"])
                    and part["source_id"] == sid,
                    "wrong earlier paragraph",
                )
            require(src[sid]["text"] not in str(receipt["messages"]), "direct source leak")
            require((not r["check"]["issues"]) == r["accepted"], "gate inconsistent")
            if r["accepted"]:
                require(diagnostics(r["text"], src[sid]) == r["check"], "bad accepted content")
        stats[stage] = audit(list(entries.values()))
        writers.extend(entries.values())
    require(len({x["id"] for x in writers}) == len(writers), "receipt collision")
    out = dict(
        historical_sources=len(src),
        cards=len(cards),
        card_attempts=len(history),
        card_output_tokens=sum(r["receipt"]["output_tokens"] for r in history.values()),
        source_sha256=hash_file(SOURCES),
        direct_sha256=hash_file(DIRECT),
        card_sha256=hash_file(TASKS),
        ledger_hashes=ledger_hashes,
        serial_output_tokens=serial_tokens,
        series=stats,
        local_output_tokens=serial_tokens + sum(a["output_tokens"] for a in stats.values()),
        local_input_tokens=sum(r["receipt"]["input_tokens"] for r in first.values())
        + sum(a["input_tokens"] for a in stats.values()),
        note="Astra means a Codex-session output. Local decoding counts exclude session text. Hashes validate files, not authorship.",
    )
    if detailed:
        save_rows(DATA / "accepted_writers.jsonl.gz", (r for r in writers if r["accepted"]))
        save(DATA / "generation_audit.json", out)
    return out


if __name__ == "__main__":
    print(dump(verify()))
