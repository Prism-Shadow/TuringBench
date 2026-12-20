"""Construct anonymous four-person floor opportunities, leaving AMI transcriptions outside the release."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from .catalog import DATA, save_json, sha256
from .common import RAW, uid, write

VERSION = "ami-floor-1"
ZIP = RAW / "ami/manual.zip"
DIGEST = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
HOME = DATA / "meetings"
META = HOME / "archive.json"
LABELS = HOME / "opportunities.jsonl.gz"
PRIVATE = Path("work") / "meetings"
PROMPTS = PRIVATE / "private.jsonl.gz"
NITE = "{http://nite.sourceforge.net/}"
ID = NITE + "id"
ROLES = ("ID", "ME", "PM", "UI")
QUESTIONS = {5, 8, 11, 13}
FLOOR = {4, 5, 6, 7, 8, 9, 11, 12, 13}
KINDS = ("all", "single", "unmarked", "support")
CAP = 18


@dataclass(frozen=True)
class Act:
    key: str
    speaker: str
    start: int
    end: int
    kind: int
    audience: tuple
    text: str


def xml(archive, name):
    return list(ET.fromstring(archive.read(name)))


def pointers(v):
    return re.findall(r"id\(([^)]+)\)", v.attrib["href"])


def segment(all_keys, anchor):
    refs = pointers(anchor)
    if len(refs) not in (1, 2):
        raise ValueError("Unknown AMI segment link")
    first = all_keys[refs[0]]
    last = all_keys[refs[-1]]
    if not 0 <= first <= last < len(all_keys):
        raise ValueError("Reversed bounds")
    return slice(first, last + 1)


def raw_acts(archive, meeting, speakers, info):
    seen = {}
    ranks = {}
    acts = {}
    for agent, role in speakers.items():
        suffix = f"{meeting}.{agent}."
        rows = xml(archive, "words/" + suffix + "words.xml")
        tags = xml(archive, "dialogueActs/" + suffix + "dialog-act.xml")
        word_index = {r.attrib[ID]: i for i, r in enumerate(rows)}
        ref = [r.attrib[ID] for r in tags]
        if len(set(ref)) != len(tags) or len(word_index) != len(rows):
            raise ValueError("Nonunique AMI id")
        seen[suffix + "dialog-act.xml"] = ref
        ranks[suffix + "dialog-act.xml"] = {v: i for i, v in enumerate(ref)}
        for d in tags:
            info["acts"] += 1
            code = [pointers(t)[0] for t in d if t.get("role") == "da-aspect"]
            if len(code) != 1:
                info["untyped"] += 1
                continue
            kind = int(code[0].split("_")[-1])
            (anchor,) = [e for e in d if e.tag == NITE + "child"]
            if not anchor.get("href").startswith(suffix + "words.xml#"):
                raise ValueError("Wrong speaker channel")
            block = rows[segment(word_index, anchor)]
            words = [w for w in block if w.tag == "w" and w.get("punc") != "true" and (w.text or "").strip()]
            if not words or any(not w.get("starttime") or not w.get("endtime") for w in words):
                info["without_timed_words"] += 1
                continue
            start = min(round(1000 * float(w.attrib["starttime"])) for w in words)
            end = max(round(1000 * float(w.attrib["endtime"])) for w in words)
            if not 0 <= start < end:
                info["empty_time"] += 1
                continue
            spoken = " ".join(" ".join((w.text or "") for w in block if w.tag == "w").split())
            audience = tuple(sorted(speakers[v] for v in d.get("addressee", "").split(",") if v))
            key = d.attrib[ID]
            if key in acts:
                raise ValueError("Conflicting act id")
            acts[key] = Act(key, role, start, end, kind, audience, spoken)
            info["timed"] += 1
            info["substantive"] += int(kind in FLOOR)
    linked = {
        pointers(t)[0]
        for e in xml(archive, f"extractive/{meeting}.summlink.xml")
        for t in e
        if t.get("role") == "extractive"
    }
    extracted = set()
    (summary,) = xml(archive, f"extractive/{meeting}.extsumm.xml")
    for e in summary:
        filename = e.attrib["href"].split("#")[0]
        ids = pointers(e)
        pair = [ranks[filename][k] for k in ids]
        if filename == "IS1004c.A.dialog-act.xml" and pair == [211, 209]:
            if linked.intersection(seen[filename][209:212]) != set(ids):
                raise ValueError("Changed summary links")
            info["reversed_endpoints_only"] += 1
            extracted.update(ids)
        else:
            extracted.update(seen[filename][segment(ranks[filename], e)])
    positive = set()
    for pair in xml(archive, f"dialogueActs/{meeting}.adjacency-pairs.xml"):
        links = {e.get("role"): pointers(e)[0] for e in pair}
        if links.get("type") != "apt_1":
            continue
        x, y = (acts.get(links.get(k)) for k in ("source", "target"))
        if x is None or y is None or x.speaker == y.speaker:
            continue
        for before, after in [(x, y), (y, x)]:
            if after.kind == 9 and before.kind in FLOOR and before.end <= after.start:
                positive.add(after.key)
    info["extractive"] += len(extracted)
    info["extractive_timed"] += len(extracted & set(acts))
    info["linked"] += len(linked)
    info["linked_only"] += len(linked - extracted)
    info["extractive_only"] += len(extracted - linked)
    return list(acts.values()), extracted, positive, linked


def bucket(act, others, positive):
    if act.kind == 9 and act.key in positive:
        return "support"
    if act.kind not in QUESTIONS:
        return None
    if not act.audience:
        return "unmarked"
    if act.audience == others:
        return "all"
    if len(act.audience) == 1 and act.audience[0] in others:
        return "single"
    return None


def opportunities(acts, summary, positive, meeting, team, year, counts, linked=frozenset(), exclusions=None):
    stop = max(v.end for v in acts)
    substantive = sorted((v for v in acts if v.kind in FLOOR), key=lambda a: (a.start, a.end, a.key))
    done = sorted(substantive, key=lambda a: (a.end, a.start, a.key))
    starts = [a.start for a in substantive]
    ends = [a.end for a in done]
    for current in done:
        rest = tuple(r for r in ROLES if r != current.speaker)
        kind = bucket(current, rest, positive)
        if not kind:
            continue
        at = current.end
        counts["candidates"] += 1
        if exclusions is not None:
            audit = exclusions[kind]
            audit["initial"] += 1
        # Every act starting by this boundary must also have ended. Require just one final speaker.
        past = bisect_left(ends, at)
        following = bisect_right(starts, at)
        if past < 2 or stop - at < 4000:
            counts["edge"] += 1
            if exclusions is not None:
                audit["edge"] += 1
            continue
        if following != past + 1 or bisect_right(ends, at) != past + 1:
            counts["overlap"] += 1
            if exclusions is not None:
                audit["overlap"] += 1
                neighbors = [v for v in substantive[:following] if v.key != current.key and v.end >= at]
                if not neighbors:
                    raise ValueError("No competing segment")
                flags = {
                    ("start" if v.start == at else "end" if v.end == at else "ongoing")
                    + ("_self" if v.speaker == current.speaker else "_other")
                    for v in neighbors
                }
                audit["+".join(sorted(flags))] += 1
            continue
        next_item = substantive[following] if following < len(substantive) else None
        if (
            next_item
            and following + 1 < len(substantive)
            and substantive[following + 1].start == next_item.start
        ):
            counts["tied_next"] += 1
            if exclusions is not None:
                audit["tied_next"] += 1
            continue
        if exclusions is not None:
            audit["eligible"] += 1
        context = [*done[max(0, past - 3) : past], current]
        if any(c.end > at for c in context):
            raise ValueError("Future transcript in prompt")
        # Only completed acts are considered by the recency rule.
        recent = next((v.speaker for v in reversed(done[:past]) if v.speaker in rest), None)
        record = uid(VERSION, "case", meeting, current.key)
        audience = current.audience if kind in ("all", "single") else ()
        label = dict(
            case=record,
            year=year,
            meeting=uid(VERSION, "session", meeting),
            group=uid(VERSION, "team", team),
            kind=kind,
            act=current.kind,
            addressed=rest.index(audience[0]) if kind == "single" else -1,
            recent=rest.index(recent) if recent else -1,
            visible=next((rest.index(v.speaker) for v in reversed(context[:-1]) if v.speaker in rest), -1),
            first=-1,
            lag=None,
            extracted=False,
            linked=False,
        )
        if next_item and next_item.start - at <= 4000 and next_item.speaker in rest:
            label.update(
                first=rest.index(next_item.speaker),
                lag=next_item.start - at,
                extracted=next_item.key in summary,
                linked=next_item.key in linked,
            )
        private = dict(
            case=record,
            roles=list(rest),
            audience=list(audience),
            turns=[[k.speaker, " ".join(k.text.split()[-32:])[-260:]] for k in context],
        )
        yield label, private


def prepare():
    if sha256(ZIP) != DIGEST:
        raise ValueError("Expected AMI public manual 1.6.2")
    info = Counter()
    teams = {}
    available = defaultdict(list)
    audit = defaultdict(Counter)
    with ZipFile(ZIP) as z:
        if max(v.date_time[0] for v in z.infolist()) > 2017:
            raise ValueError("Review historical dates")
        metadata = {r.attrib["observation"]: r for r in xml(z, "corpusResources/meetings.xml")}
        sessions = sorted(
            n.split("/")[1].split(".")[0]
            for n in z.namelist()
            if n.startswith("extractive/") and n.endswith(".extsumm.xml")
        )
        for m in sessions:
            mt = metadata[m]
            year = 2000 + int(mt.attrib["dateOnly"][-2:])
            speakers = {v.attrib["nxt_agent"]: v.attrib["role"] for v in mt}
            if (
                mt.get("type") != "scenario"
                or sorted(speakers.values()) != list(ROLES)
                or year not in (2004, 2005)
            ):
                raise ValueError("Unexpected meeting design")
            team = m[:-1]
            identity = tuple(sorted(v.attrib["global_name"] for v in mt))
            if teams.setdefault(team, identity) != identity:
                raise ValueError("Changing meeting roster")
            info["sessions"] += 1
            acts, summary, positive, linked = raw_acts(z, m, speakers, info)
            for record, private in opportunities(acts, summary, positive, m, team, year, info, linked, audit):
                available[record["kind"], team].append((record, private))
    if (len(sessions), len(teams), len({s for t in teams.values() for s in t})) != (137, 35, 140):
        raise ValueError("Roster overlap or missing meetings")
    eligible = Counter()
    selected = []
    for (kind, team), tuples in available.items():
        groups = sorted(tuples, key=lambda x: uid(VERSION, "order", x[0]["case"]))
        eligible[kind] += len(tuples)
        selected.extend(groups if kind in ("all", "single") else groups[:CAP])
    selected.sort(key=lambda z: z[0]["case"])
    labels, secret = zip(*selected, strict=True)
    if (
        len({r["case"] for r in labels}) != len(selected)
        or sum(info[k] for k in ("edge", "overlap", "tied_next")) + sum(eligible.values())
        != info["candidates"]
    ):
        raise ValueError("Mismatched AMI counts")
    write(LABELS, labels)
    write(PROMPTS, secret)
    retained = Counter(r["kind"] for r in labels)
    save_json(
        META,
        dict(
            version=VERSION,
            archive=DIGEST,
            groups=len(teams),
            counts=dict(info),
            eligible=dict(eligible),
            selection={k: dict(audit[k]) for k in KINDS},
            cap=CAP,
            retained=dict(retained),
            labels=sha256(LABELS),
            private=sha256(PROMPTS),
        ),
    )
    print(dict(info), dict(eligible), dict(retained), len(selected), flush=True)


if __name__ == "__main__":
    prepare()
