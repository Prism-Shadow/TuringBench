"""Rebuild what was seen in 2021 on RoFT. Only aggregate choices, timing positions and measurements leave the workspace."""

from __future__ import annotations

import ast
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone

from . import writing
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

SOURCE = RAW / "roft/roft.csv"
HASH = "3cd04530195c3223435a726eee3019968f1028bd268f2172d567c9be104d82dd"
HOME = DATA / "boundary"
RECORDS = HOME / "displays.jsonl.gz"
INDEX = HOME / "sample.json"
VARIANCE = HOME / "reader_variance.json"
OUT = RESULTS / "boundary"
SUMMARY = OUT / "readers.json"
GENRES = ("New York Times", "Presidential Speeches", "Short Stories", "Recipes")
MODELS = ("human", "baseline", "gpt2", "gpt2-xl", "finetuned", "ctrl-Politics", "ctrl-nocode", "davinci")
REASONS = (
    "irrelevant",
    "common_sense",
    "contradicts_sentence",
    "contradicts_knowledge",
    "grammar",
    "repetition",
    "coreference",
    "generic",
)
CUTOFF = datetime(2022, 1, 1, tzinfo=timezone.utc)
OTHER = 1 << len(REASONS)
REPEAT = 1 << REASONS.index("repetition")


def selection(text):
    """Preserve fixed options as bits. Do not export free-form responses or any hashes of them."""
    raw = ast.literal_eval(text)
    if not isinstance(raw, list) or any(type(v) is not str for v in raw):
        raise ValueError("Unexpected reader options")
    mask = 0
    for reason in raw:
        mask |= 1 << REASONS.index(reason) if reason in REASONS else OTHER
    return mask


def sentences(prompt, continuation, last):
    """A zero-based last human index of 0 means a transition between sentences 1 and 2."""
    head = prompt.split("_SEP_")
    if not 0 <= last <= 9 or last != len(head) - 1:
        raise ValueError("Prompt length does not match boundary")
    parts = head + (continuation.split("_SEP_") if continuation else [])
    chosen = tuple(" ".join(t.split()) for t in parts[:10])
    return chosen if len(chosen) == 10 and all(chosen) else None


def repeat4(display):
    seen = set()
    out = []
    for sentence in display:
        words = writing.TOKEN.findall(sentence.casefold())
        grams = [tuple(words[j : j + 4]) for j in range(len(words) - 3)]
        unique = set(grams)
        out.append(int(len(unique) < len(grams) or bool(unique & seen)))
        seen.update(unique)
    return out[1:]


def role(model):
    if model == "human":
        return "all-human"
    return "splice" if model == "baseline" else "machine"


def marks(model, true, prediction):
    if model == "human":
        return "clear" if prediction == 9 else "false"
    if prediction == 9:
        return "none"
    return "early" if prediction < true else ("on" if prediction == true else "late")


def raw():
    if sha256(SOURCE) != HASH:
        raise ValueError("Different RoFT release")
    count = Counter()
    bad = Counter()
    archive = []
    with SOURCE.open(encoding="utf-8", newline="") as f:
        for ordinal, r in enumerate(csv.DictReader(f)):
            stamp = datetime.fromisoformat(r["date"])
            count["rows"] += 1
            if stamp >= CUTOFF:
                continue
            if stamp.year != 2021 or r["group"] not in ("A", "B") or not r["annotator"]:
                raise ValueError("Unexpected time or group")
            count["before"] += 1
            archive.append((stamp, ordinal, r))
    archive.sort()
    start, end = archive[0][0], archive[-1][0]
    panels = {}
    judges = defaultdict(dict)
    prompts = {}
    for _, i, r in archive:
        m = r["model"]
        h = int(r["true_boundary_index"])
        p = int(r["predicted_boundary_index"])
        if (
            m not in MODELS
            or r["dataset"] not in GENRES
            or bool(r["gen_body"]) == (m == "human")
            or not 0 <= p <= 9
            or float(r["points"]) != (max(5 - (p - h), 0) if p >= h else 0)
        ):
            raise ValueError("Inconsistent label or game score")
        shown = sentences(r["prompt_body"], r["gen_body"], h)
        if shown is None:
            count["incomplete"] += 1
            bad[m] += 1
            continue
        if h == 9 and m != "human":
            raise ValueError("Unexpected generation after ten sentences")
        if prompts.setdefault(r["prompt"], shown[: h + 1]) != shown[: h + 1]:
            raise ValueError("Multiple openings for a prompt")
        group = uid("roft-prompt", r["prompt"])
        if shown not in panels:
            panels[shown] = dict(
                case=uid("roft-display", i),
                group=group,
                genre=r["dataset"],
                model=m,
                last=h,
                repeat=repeat4(shown),
            )
        panel = panels[shown]
        if (group, r["dataset"], m, h) != (panel["group"], panel["genre"], panel["model"], panel["last"]):
            raise ValueError("Displayed sentences have conflicting origins")
        seen = judges[panel["case"]]
        if r["annotator"] in seen:
            count["duplicates"] += 1
            continue
        mask = selection(r["reason"])
        if p == 9 and mask:
            count["reasons_without_stop"] += 1
            mask = 0
        seen[r["annotator"]] = (r["group"], p, mask)
        count["kept"] += 1
    items = {}
    texts = {}
    for x, rec in panels.items():
        key = rec["case"]
        rec["answers"] = [[*a, n] for a, n in sorted(Counter(judges[key].values()).items())]
        items[key] = rec
        texts[key] = x
    summary = dict(
        source=HASH,
        counts=dict(count),
        incomplete=dict(bad),
        first=start.date().isoformat(),
        last=end.date().isoformat(),
        displays=len(panels),
        prompts=len(prompts),
        readers=len({j for a in judges.values() for j in a}),
        options=[*REASONS, "other"],
    )
    if (
        len(items) != len(panels)
        or count["before"] != count["incomplete"] + count["duplicates"] + count["kept"]
        or count["rows"] != 27614
        or count["before"] != 20043
    ):
        raise ValueError("Changed RoFT sample")
    return [items[k] for k in sorted(items)], judges, texts, summary


def export():
    from .boundary_study import private_components

    data, readers, _, sample = raw()
    write(RECORDS, data)
    sample["data"] = sha256(RECORDS)
    save_json(INDEX, sample)
    print(sample, flush=True)
    if data != list(checked()):
        raise ValueError("Failed to reload display counts")
    save_json(VARIANCE, dict(index=sha256(INDEX), components=private_components(data, readers)))


def checked():
    sample = load_json(INDEX)
    if (
        sample["data"] != sha256(RECORDS)
        or sample["source"] != HASH
        or sample["options"] != [*REASONS, "other"]
    ):
        raise ValueError("Stale RoFT observations")
    seen = set()
    groups = set()
    total = 0
    for rec in read(RECORDS):
        if (
            set(rec) != {"case", "group", "genre", "model", "last", "repeat", "answers"}
            or rec["case"] in seen
            or not rec["answers"]
            or rec["model"] not in MODELS
            or rec["genre"] not in GENRES
            or len(rec["repeat"]) != 9
            or not set(rec["repeat"]) <= {0, 1}
            or rec["last"] not in range(10)
            or (rec["last"] == 9) != (rec["model"] == "human")
        ):
            raise ValueError("Unexpected display record")
        seen.add(rec["case"])
        groups.add(rec["group"])
        observed = set()
        for arm, pred, mask, n in rec["answers"]:
            if (
                arm not in ("A", "B")
                or pred not in range(10)
                or mask not in range(2 * OTHER)
                or (pred == 9 and mask)
                or not isinstance(n, int)
                or n < 1
                or (arm, pred, mask) in observed
            ):
                raise ValueError("Unexpected vote counts")
            observed.add((arm, pred, mask))
            total += n
        yield rec
    if (len(seen), len(groups), total) != (sample["displays"], sample["prompts"], sample["counts"]["kept"]):
        raise ValueError("Changed sample denominators")


if __name__ == "__main__":
    export()
