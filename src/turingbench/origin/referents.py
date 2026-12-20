"""Resolve pre-2022, manually annotated references. Keep all utterances in the private workspace."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from .catalog import DATA, RESULTS, save_json, sha256
from .common import RAW, uid, write

VERSION = "referent-v1"
HOME = DATA / "referents"
SUMMARY = RESULTS / "referents"
PRIVATE = Path("work/referents")
INDEX = HOME / "sample.json"
LABELS = HOME / "tasks.jsonl.gz"
QUERIES = PRIVATE / "prompts.jsonl.gz"
ROOT = RAW / "coref"
HASHES = {
    "mudoco_calling.json": "73328d3f7d4035a400ccdb9c05e5f1d724c0768c767ea8cb929dc5883d0004e0",
    "mudoco_messaging.json": "8d8a5a61c409110008870ae991cced0f28ab85a0ea8ce15b5e3569252edc8951",
    "mudoco_music.json": "4b9253c49a460ca1a86dd546560ec2d836827946c139012dc084eac3923513e5",
    "mudoco_news.json": "2db846a78847edf878276b2f4c2338d71ac50472ef536ddee7aca2cbae5f6745",
    "mudoco_reminders.json": "2047b0ac4e890767ce9bb8879bce100820e5d2ad7019d16959bd1f140627445e",
    "mudoco_weather.json": "7be4c6469c072385d926fe80fd4e2bb888aef18bcf7b4aa5ebbf6bd74d2bb032",
    "source-data.zip": "8f2396b96a5254df06ff7d856f78ff1f5438e1ce7d037e7a7f40152bb6e0c1cd",
    "task4.zip": "726e9a9a94a21bd308617d601028eda100595e5e59083c60d6734a5d60f34eae",
    "task5.zip": "9ea1107e1503e9f6adcf62d593880b53405f269e5212a2d4585210738cd79991",
}
LIMIT = 2000
FIELDS = frozenset(("名称", "商品名称", "片名", "车次信息", "航班信息", "班号", "车系", "系列"))
NAME = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}")
PRON = re.compile(r"(?:him|his|hers|her|she|he|their|them|they)", re.I)
EXCLUDE = set(
    "I Me My MySelf You Your It Them They Us We Our Someone He His She Her Myself Who This That Anyone Somebody Nobody The A An No Yes Hi Hello Okay Ok Sir Please Dad Mom Mum Mother Father Aunt Uncle Brother Sister Grandma Grandpa Grandmother Grandfather Son Daughter Cousin Husband Wife Baby Daddy Mommy Grandma Boss".lower().split()
)
MARK = ("【", "】")
UNSAFE = re.compile(r"(?i)(?:[\w.+-]+@|https?:|www\.|(?:\d[-.\s]?){7,}|【|】)")


def compact(text):
    return re.sub(r"\s+", "", text)


def unique(items):
    row = dict(items)
    if len(items) != len(row):
        raise ValueError("Duplicate keys in raw archive")
    return row


@dataclass(frozen=True)
class Question:
    language: str
    topic: str
    dialogue: str
    history: tuple[str, ...]
    marked: str
    target: str
    pool: tuple[str, ...]
    split: str

    def key(self):
        return uid(VERSION, "trial", self.dialogue, self.history, self.marked, self.target)

    def group(self):
        return self.language, self.topic, len(self.history) % 2, self.marked

    def positions(self, target):
        x = re.escape(target)
        if self.language == "en":
            x = r"(?<!\w)" + x + r"(?!\w)"
        return [(i, m.end()) for i, line in enumerate(self.history) for m in re.finditer(x, line, re.I)]

    def competitor(self):
        rivals = [
            name
            for name in self.pool
            if allowed(self.target, name, self.language)
            and name.casefold() not in self.marked.casefold()
            and self.positions(name)
        ]
        if rivals:
            return max(rivals, key=lambda name: (self.positions(name)[-1], name))

    def usable(self):
        return (
            self.history
            and 1 < len(self.target) <= 45
            and self.positions(self.target)
            and self.target.casefold() not in self.marked.casefold()
            and not any(
                UNSAFE.search(x)
                for x in (*self.history, self.marked.replace(MARK[0], "").replace(MARK[1], ""), self.target)
            )
            and sum(map(len, self.history)) + len(self.marked) < 1700
            and self.marked.count(MARK[0]) == self.marked.count(MARK[1]) == 1
        )


def allowed(a, b, language):
    a, b = a.casefold(), b.casefold()
    if a in b or b in a or not 1 < len(b) <= 45 or UNSAFE.search(b):
        return False
    return language != "en" or not set(a.split()) & set(b.split())


def co_spans(tokens):
    """Return only syntactically complete chains inside one utterance."""
    mentions = []
    pending = {}
    start = 0
    for text, tag in tokens:
        stop = start + len(text)
        for piece in tag.split("|"):
            if piece == "-":
                continue
            if not re.fullmatch(r"\(?\d+\)?", piece):
                return []
            label = piece.strip("()")
            if piece.startswith("("):
                if label in pending:
                    return []
                pending[label] = start
            if piece.endswith(")"):
                if label not in pending:
                    return []
                mentions.append((label, pending.pop(label), stop))
        start = stop
    return [] if pending else mentions


def conll(blocks):
    who = None
    name, utterances, tokens = None, [], []
    for raw in blocks:
        line = raw.decode("utf-8").strip("\r\n")
        if line.startswith("#begin"):
            if name is not None:
                raise ValueError("Nested document")
            name = line.split("tc/all/")[1].split(");")[0]
        elif not line or line.startswith("#end"):
            if tokens:
                utterances.append((who, "".join(v[0] for v in tokens), co_spans(tokens)))
                tokens = []
            if line.startswith("#end"):
                yield name, utterances
                name, utterances = None, []
        else:
            cols = line.split("\t")
            if len(cols) != 14 or int(cols[2]) != len(tokens) or not name:
                raise ValueError("Invalid sentence in CoNLL archive")
            if tokens and who != cols[9]:
                raise ValueError("Invalid role")
            who = cols[9]
            tokens.append((compact(cols[3]), cols[-1]))
    if tokens or name:
        raise ValueError("Incomplete document")


def position(q, j, start, end):
    return (
        q[:start] + MARK[0] + q[start:end] + MARK[1] + q[end:] if 0 <= start < end <= len(q) and j > 0 else ""
    )


def chinese_candidates(source, form, turns, audit):
    original = source["dialogue"]
    if len(original) * 2 != len(turns) or len(form["dial"]) != len(original):
        audit["length_mismatch"] += 1
        return
    chains = defaultdict(set)
    names = defaultdict(set)
    history = []
    for j, (who, text, tags) in enumerate(turns):
        i = j // 2
        base = original[i]
        item = form["dial"][i]
        if who != ("user", "system")[j % 2] or item["turn"] != i or base["turn_id"] != i:
            audit["order_mismatch"] += 1
            return
        usr = item["usr"]
        text5 = usr["transcript"] if j % 2 == 0 else item["sys"]["sent"]
        if not text or text != compact(text5) or text != compact(base[who + "_utterance"]):
            audit["prefix_mismatch"] += 1
            return
        if who == "user" and "指代" in usr["phenomena"]:
            audit["links_checked"] += 1
            resolved = compact(usr["transcript_complete"])
            options = []
            for label, start, end in tags:
                matches = sorted(k for k in chains[label] if k in names and k in resolved and k not in text)
                if len(matches) != 1 or not re.search("[他她它这那其该此前后上]", text[start:end]):
                    continue
                target = matches[0]
                if len(names[target]) != 1:
                    continue
                topic = next(iter(names[target]))
                marked = position(text, j, start, end)
                pool = tuple(sorted(k for k in names if topic in names[k]))
                candidate = Question(
                    "zh", topic, form["goal_id"], tuple(history), marked, target, pool, form["split"]
                )
                if marked and candidate.usable():
                    options.append(candidate)
            if len({v.target for v in options}) == 1:
                yield min(options, key=lambda v: v.key())
        if who == "system":
            for action in base["system_actions"]:
                if len(action) != 4:
                    continue
                verb, topic, field, value = action
                if verb not in ("Recommend", "Inform") or field not in FIELDS or not isinstance(value, str):
                    continue
                name = compact(value)
                if not topic or topic == "通用":
                    continue
                if len(name) > 1 and name in text:
                    names[name].add(topic)
        for label, start, end in tags:
            chains[label].add(text[start:end])
        history.append(text)


def chinese(audit):
    with (
        ZipFile(ROOT / "source-data.zip") as original,
        ZipFile(ROOT / "task4.zip") as chains,
        ZipFile(ROOT / "task5.zip") as rewritten,
    ):
        for split, stem, subset in [
            ("train", "all_train", "/train."),
            ("dev", "all_dev", "/dev."),
            ("test", "all_test", "/all_test/"),
        ]:

            def load(z):
                (target,) = (p for p in z.namelist() if ("/" + stem) in p and p.endswith(".json"))
                return json.loads(z.read(target))

            rows = load(original)
            source = unique([(r["dialogue_id"], r) for r in rows])
            tasks = load(rewritten)

            def identifier(r):
                code = r["goal_id"].split("###")[0].replace("_goal_", "/").replace("-", "_")
                return code if re.search(r"_v\d+$", code) else code + "_v1"

            index = unique([(identifier(r), r) for r in tasks])
            if len(tasks) != len(index) or len(source) != len(index):
                raise ValueError("Corpus versions cannot be joined")
            audit["dialogues"] += len(index)
            audit["utterances"] += sum(2 * len(r["dialogue"]) for r in rows)
            (key,) = (p for p in chains.namelist() if subset in p and p.endswith("_conll"))
            with chains.open(key) as f:
                for name, turns in conll(f):
                    if name.endswith("_v1") and name not in index and name[:-3] in index:
                        name = name[:-3]
                    item = index.pop(name)
                    if item["goal_id"] not in source:
                        audit["id_mismatch"] += 1
                        continue
                    item["split"] = split
                    yield from chinese_candidates(source[item["goal_id"]], item, turns, audit)
            if index:
                raise ValueError("Missing CoNLL documents")
            del tasks, rows, source


def span_key(entity):
    return (entity["turn_id"], entity["span"]["start"], entity["span"]["end"], entity["text"])


def valid_span(turn, mention):
    n, start, end, value = span_key(mention)
    return (
        n == turn["number"]
        and 0 <= start < end <= len(turn["utterance"])
        and turn["utterance"][start:end] == value
    )


def english_candidates(topic, key, dialogue, audit):
    turns = dialogue["turns"]
    if any(u["number"] != i for i, u in enumerate(turns, 1)):
        return
    history = []
    people = set()
    for j, t in enumerate(turns):
        current = t["utterance"]
        if not current.strip():
            return
        pronoun_spans = {span_key(q)[1:3] for q in t["references"].get("personal_pronoun", [])}
        compounds = {span_key(z) for rel in t["links"] if len(rel) != 2 for z in rel}
        links = defaultdict(set)
        for edge in t["links"]:
            if len(edge) == 2:
                left, right = edge
                links[span_key(right)].add(span_key(left))
        for pronoun in t["references"].get("personal_pronoun", []):
            if not valid_span(t, pronoun) or not PRON.fullmatch(pronoun["text"]):
                continue
            audit["links_checked"] += 1
            ref = span_key(pronoun)
            if ref in compounds or len(links[ref]) != 1:
                continue
            (target,) = links[ref]
            if target not in people or target in compounds:
                continue
            _, start, end, _ = ref
            marked = position(current, j, start, end)
            pool = tuple(sorted({v[-1] for v in people}))
            item = Question("en", topic, key, tuple(history), marked, target[-1], pool, dialogue["split"])
            if marked and item.usable():
                yield item
        for entity in t["named_entities"].get("person", []):
            text = entity["text"]
            if (
                NAME.fullmatch(text)
                and not set(text.lower().split()) & EXCLUDE
                and valid_span(t, entity)
                and span_key(entity)[1:3] not in pronoun_spans
            ):
                people.add(span_key(entity))
        history.append(current)


def english(audit):
    entries = []
    for path in sorted(k for k in HASHES if k.startswith("mudoco_")):
        data = json.loads((ROOT / path).read_bytes(), object_pairs_hook=unique)
        if path != "mudoco_" + data["domain"] + ".json":
            raise ValueError("Unexpected group")
        for key, dialogue in data["dialogs"].items():
            corpus = uid(VERSION, "turns", [u["utterance"].casefold() for u in dialogue["turns"]])
            missing = any(v["number"] != j for j, v in enumerate(dialogue["turns"], 1))
            entries.append((key, corpus, data["domain"], dialogue, missing))
    ids = Counter(v[0] for v in entries)
    texts = Counter(v[1] for v in entries)
    audit.update(
        dialogues=len(entries),
        unique_id=len(ids),
        unique_text=len(texts),
        missing_number=sum(v[-1] for v in entries),
        utterances=sum(len(v[3]["turns"]) for v in entries),
    )
    for key, corpus, topic, dialogue, missing in entries:
        if missing or ids[key] != 1 or texts[corpus] != 1:
            audit["excluded_dialogues"] += 1
            continue
        yield from english_candidates(topic, key, dialogue, audit)


def pairing(items):
    """One naturally matched, identical-turn pair per two distinct conversations."""
    by_phrase = defaultdict(list)
    rank = {q: q.key() for q in items}
    for v in items:
        by_phrase[v.group()].append(v)
    used = set()
    for group in sorted(by_phrase, key=lambda k: uid(VERSION, "pair", k)):
        pool = sorted(by_phrase[group], key=rank.get)
        for i, q in enumerate(pool):
            if q.dialogue in used:
                continue
            for other in pool[i + 1 :]:
                if (
                    other.dialogue != q.dialogue
                    and other.dialogue not in used
                    and allowed(q.target, other.target, q.language)
                    and not q.positions(other.target)
                    and not other.positions(q.target)
                ):
                    used.update((q.dialogue, other.dialogue))
                    yield [q, other]
                    break


def competition(items):
    valid = [(v, rival) for v in items if (rival := v.competitor())]
    used = set()
    for q, rival in sorted(valid, key=lambda pair: pair[0].key()):
        if q.dialogue not in used:
            used.add(q.dialogue)
            yield [q, rival]


def label(q, kind, other, group):
    options = sorted((q.target, other))
    a, b = map(q.positions, options)
    y = options.index(q.target)
    dest = (a, b)[y]
    case = uid(VERSION, group, "case", q.dialogue, q.history)
    nearest = int(b[-1] > a[-1]) if a and b else int(not a)
    most = int(len(b) > len(a)) if len(a) != len(b) else nearest
    if bool(a and b) != (kind == "both") or not dest:
        raise ValueError("Inconsistent earlier mentions")
    desc = dict(
        case=case,
        group=group,
        wording=uid(VERSION, "same", q.language, q.marked),
        language=q.language,
        kind=kind,
        topic=q.topic,
        y=y,
        nearest=nearest,
        most=most,
        depth=len(q.history),
        distance=len(q.history) - dest[-1][0],
        speaker=len(q.history) % 2,
        mentions=[len(a), len(b)],
        split=q.split,
    )
    private = dict(case=case, history=list(q.history), current=q.marked, options=options, language=q.language)
    return desc, private


def select(language, items, stats):
    if any(q.language != language for q in items):
        raise ValueError("Mixed languages")
    stats["eligible"] = len(items)
    stats["dialogues_eligible"] = len({v.dialogue for v in items})
    for kind, chooser in [("paired", pairing), ("both", competition)]:
        jobs = []
        for q, p in chooser(items):
            keys = [q.key(), p.key()] if kind == "paired" else [q.key()]
            group = uid(VERSION, kind, sorted(keys))
            first = label(q, kind, p.target if kind == "paired" else p, group)
            unit = [first]
            if kind == "paired":
                b = label(p, kind, q.target, group)
                if (
                    q.group() != p.group()
                    or first[0]["y"] == b[0]["y"]
                    or first[1]["options"] != b[1]["options"]
                ):
                    raise ValueError("Not a natural contrast")
                unit.append(b)
            jobs.append((group, unit))
        stats[kind + "_units"] = len(jobs)
        for group, unit in sorted(jobs)[:LIMIT]:
            yield from unit


def prepare():
    for name, digest in HASHES.items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Different historical sources")
    audit = {}
    pairs = []
    for lang, loader in (("zh", chinese), ("en", english)):
        stats = Counter()
        rows = list(loader(stats))
        pairs.extend(select(lang, rows, stats))
        audit[lang] = dict(stats)
        print(lang, audit[lang], flush=True)
    pairs.sort(key=lambda x: x[0]["case"])
    tasks, queries = zip(*pairs, strict=True)
    if len(set(t["case"] for t in tasks)) != len(tasks):
        raise ValueError("Two cases coincide")
    write(QUERIES, queries)
    write(LABELS, tasks)
    report = dict(
        version=VERSION,
        sources=HASHES,
        audit=audit,
        n=len(tasks),
        questions=sha256(QUERIES),
        tasks=sha256(LABELS),
    )
    save_json(INDEX, report)
    print("Referent decisions", len(tasks), flush=True)


if __name__ == "__main__":
    prepare()
