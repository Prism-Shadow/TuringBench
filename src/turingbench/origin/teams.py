"""Secondary analyses of anonymized historical two-player traces. No game logic or graphics."""

from __future__ import annotations

import ast
import gc
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from . import actions, games
from .catalog import DATA, RESULTS, matrix, schema, vector
from .common import RAW, read, uid, write

D = "game-cooperation"
DATASET = DATA / "teams.jsonl.gz"
FOLDER = RESULTS / "teams"
HH19 = "hh2019"
HH20 = "hh2020"
MIX = "mixed"
COHORTS = (MIX, HH19, HH20)
STOPS = ("short", "common", "up_to_400")
SHAPES = ("full", "active", "no_op", "early")
ALLOWED = {
    "state",
    "next_state",
    "joint_action",
    "reward",
    "score",
    "cur_gameloop",
    "layout_name",
    "run",
    "workerid_num",
    "round_num",
    "completed",
    "is_leader",
    "trial_id",
    "player_0_id",
    "player_1_id",
    "player_0_is_human",
    "player_1_is_human",
}
ARCHIVES = {
    HH19: ("2019.pkl", 64434625, "0a987223072b8c62748e7789ca9c1143a43c9317", 119177),
    HH20: ("2020.pkl", 100232294, "7665caa99bfa0db13b47d8bd31871c6c938ffee6", 113347),
}
DIRECTIONS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
TRANSFER = {"onion", "tomato", "dish"}


def columns(cohort):
    if cohort == MIX:
        return games.game_columns()
    name, size, digest, n = ARCHIVES[cohort]
    p = RAW / "teams" / name
    if p.stat().st_size != size:
        raise ValueError("Unexpected historical archive size")
    # Compare with the historical Git blob *before* decoding. Resolve named objects only as passive records.
    with p.open("rb") as f:
        h = hashlib.sha1(f"blob {size}\0".encode())
        for raw in iter(lambda: f.read(1024**2), b""):
            h.update(raw)
        if h.hexdigest() != digest:
            raise ValueError("Wrong edition")
        f.seek(0)
        df = games._Reader(f).load().data
        pack = df["_data" if cohort == HH19 else "_mgr"].data
    out = {}
    for block, labels in zip(pack[1], pack[2], strict=True):
        keys = labels.args[1]["data"].data[-1]
        _, shape, t, order, values = block.data
        kind = t.args[0]
        if shape != (len(keys), n) or kind not in ("O8", "f8", "i8", "b1") or order and len(keys) > 1:
            raise ValueError("Different data frame encoding")
        if kind != "O8":
            values = np.frombuffer(values, dtype="<" + kind)
        if len(values) != len(keys) * n:
            raise ValueError("Missing observations")
        for i, key in enumerate(keys):
            if key in ALLOWED:
                if key in out:
                    raise ValueError("Duplicate column")
                out[key] = values[i * n : (i + 1) * n]
    return out


def parse(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return ast.literal_eval(value)


def sessions(c, cohort):
    groups = defaultdict(list)
    matching = {}
    names = {}
    for i, layout in enumerate(c["layout_name"]):
        if cohort == HH20:
            if not c["player_0_is_human"][i] or not c["player_1_is_human"][i]:
                raise ValueError("Nonhuman among human controls")
            a, b = c["player_0_id"][i], c["player_1_id"][i]
            if a == b or matching.setdefault(a, b) != b or matching.setdefault(b, a) != a:
                raise ValueError("A participant appears in multiple teams")
            key = uid("pair2020", sorted((a, b)))
            case = uid("game2020", c["trial_id"][i])
            record = (key, layout, HH20, 0)
        elif cohort == HH19:
            if not c["completed"][i] or not c["is_leader"][i]:
                raise ValueError("Incomplete or duplicate perspective")
            parts = (str(c["run"][i]), str(int(c["workerid_num"][i])), str(float(c["round_num"][i])), layout)
            case = uid("hh", parts, 0)
            record = (uid("leader", *parts[:2]), layout, HH19, 0)
        else:
            pid = int(c["workerid_num"][i])
            loc = uid(pid, layout, int(c["round_num"][i]))
            case = uid("case", D, "coop.pkl", loc)
            record = (uid("group", f"coop:{pid}"), layout, c["model_type"][i], int(c["player_index"][i]))
        if record != names.setdefault(case, record):
            raise ValueError("A game spans different teams")
        groups[case].append(i)
    for case, ix in sorted(groups.items()):
        order = sorted(ix, key=c["cur_gameloop"].__getitem__)
        seq = [int(c["cur_gameloop"][i]) for i in order]
        if seq != list(range(seq[0], seq[0] + len(order))):
            raise ValueError("Missing time step")
        group, layout, source, actor = names[case]
        if actor not in (0, 1):
            raise ValueError("Invalid seat")
        yield dict(case=case, cohort=cohort, group=group, layout=layout, policy=source, seat=actor), order


def continuous(c, ix):
    states = [parse(c["state"][i]) for i in ix]
    if "next_state" in c:
        after = [parse(c["next_state"][i]) for i in ix]
    else:
        # Only the observed next state may be used. The last action has no successor.
        after = states[1:]
        states = states[:-1]
        ix = ix[:-1]
    if any(
        t["players"] != u["players"] or t["objects"] != u["objects"]
        for t, u in zip(after[:-1], states[1:], strict=True)
    ):
        raise ValueError("Noncontinuous state")
    moves = [parse(c["joint_action"][i]) for i in ix]
    for action, new in zip(moves, after, strict=True):
        for a, p in zip(action, new["players"], strict=True):
            k = games.action(a)
            if k in DIRECTIONS and DIRECTIONS[k] != tuple(p["orientation"]):
                raise ValueError("Action-state alignment error")
    rewards = [int(c["reward"][i]) for i in ix]
    return dict(state=states, next_state=after, joint_action=moves, reward=rewards)


def add(x, step):
    return (x[0] + step[0], x[1] + step[1])


def conflict(state, new, pair, walked):
    if not set(pair) <= DIRECTIONS.keys():
        return False
    a, b = (tuple(p["position"]) for p in state["players"])
    if [a, b] != [tuple(p["position"]) for p in new["players"]]:
        return False
    x, y = (add(pos, DIRECTIONS[v]) for pos, v in zip((a, b), pair, strict=True))
    return (x, y) == (b, a) or x == y and x in walked


def held(player):
    item = player.get("held_object")
    return item["name"] if item else None


def standing(state):
    items = state["objects"]
    if isinstance(items, dict):
        items = items.values()
    return {tuple(item["position"]): item["name"] for item in items if item["name"] in TRANSFER}


def transfers(state, new, pair, open_items):
    before, after = standing(state), standing(new)
    events = []
    for actor, (a, b, m) in enumerate(zip(state["players"], new["players"], pair, strict=True)):
        if m != "I":
            continue
        target = add(a["position"], a["orientation"])
        had, now = held(a), held(b)
        if had in TRANSFER and now is None and target not in before and after.get(target) == had:
            open_items[target] = (actor, had)
            events.append(("placed", actor))
        if had is None and now in TRANSFER and before.get(target) == now and target not in after:
            if open_items.get(target) == (1 - actor, now):
                events.append(("received", actor))
                events.append(("passed", 1 - actor))
    for pos, (_, obj) in list(open_items.items()):
        if after.get(pos) != obj:
            del open_items[pos]
    return events


def process(data, events, n, seat, cohort):
    a, b = (events[k]["events"][:n] for k in (seat, 1 - seat))
    states = data["state"][:n]
    outcomes = data["next_state"][:n]
    walked = {tuple(p["position"]) for frame in (states + outcomes) for p in frame["players"]}
    # Summarize both seats relative to seat 0 of the report (the human for mixed pairs).
    sides = [Counter(), Counter()]
    collisions = Counter()
    actions = [(v[0], v[1]) for v in a]
    ongoing = False
    waiting = {}
    for i, (left, right, s, t) in enumerate(zip(a, b, states, outcomes, strict=True)):
        if (right[1], right[0]) != actions[i]:
            raise ValueError("Mismatched players")
        for j, event in enumerate((left, right)):
            sides[j].update(
                dict(
                    wait=int(event[0] == "W"),
                    act=int(event[0] == "I"),
                    near=event[2],
                    blocked_near=event[2] * event[4],
                    blocked=event[4],
                )
            )
        pair = (left[0], right[0]) if seat == 0 else (right[0], left[0])
        for field, who in transfers(s, t, pair, waiting):
            sides[int(who != seat)][field] += 1
        hit = conflict(s, t, pair, walked)
        if hit:
            collisions["steps"] += 1
            if not ongoing:
                collisions["episodes"] += 1
                if i + 1 < n:
                    collisions["observable"] += 1
                    old = actions[i]
                    keep = [int(v == p) for v, p in zip(old, actions[i + 1], strict=True)]
                    collisions[
                        ("both_change", "second_only", "first_only", "both_repeat")[2 * keep[0] + keep[1]]
                    ] += 1
                    for j, unchanged in enumerate(keep):
                        sides[j]["repeated"] += unchanged
        ongoing = hit
    rewards = data["reward"][:n]
    if cohort != HH20 and any(v not in (0, 5, 10) for v in rewards):
        raise ValueError("Unrecognized delivery scores")
    return dict(
        n=n,
        reward=sum(rewards),
        dual_wait=sum(v == ("W", "W") for v in actions),
        collision=collisions,
        sides=sides,
    )


def observations(data, seat, n, columns):
    from .pack import transforms

    pair = [{"events": data[k]["events"][:n]} for k in (seat, 1 - seat)]

    def encode(sides):
        return [vector(columns, actions.features(v, D)) for v in sides]

    out = {"full": encode(pair)}
    if n >= 100:
        out["early"] = encode([dict(events=item["events"][:100]) for item in pair])
    for name, side_values in transforms(dict(domain=D, human=pair[0], ai=pair[1])):
        if name in ("active", "no_op"):
            out[name] = [vector(columns, v) for v in side_values]
    return out


def collect_cohort(cohort, cols):
    original = {r["case"]: r for r in matrix(D)}
    leaders = {r["case"]: r for r in read(DATA / "game-cooperation-stress.jsonl.gz")}
    by_group = defaultdict(Counter)
    if cohort == HH19:
        for r in leaders.values():
            by_group[r["group"]][tuple(r["x"])] += 1
    c = columns(cohort)
    rows = []
    for meta, order in sessions(c, cohort):
        case, seat = meta["case"], meta["seat"]
        seq = continuous(c, order)
        length = len(seq["state"])
        views = [games.player_view(seq, range(length), p) for p in (0, 1)]
        primary = None
        if cohort == MIX:
            primary = original.pop(case)
            x = [vector(cols, actions.features(views[k], D)) for k in (seat, 1 - seat)]
            if x != primary["x"] or meta["group"] != primary["group"] or meta["policy"] != primary["model"]:
                raise ValueError("Different original game")
        window = min(400, length)
        signals = {}
        if not primary or primary["split"] == "test":
            signals = observations(views, seat, window, cols)
        if cohort == HH19:
            if leaders[case]["group"] != meta["group"] or signals["full"][0] != leaders[case]["x"]:
                raise ValueError("Changed historical leader observation")
            for v in signals["full"]:
                by_group[meta["group"]][tuple(v)] -= 1
        sizes = dict(short=100, common=300, up_to_400=window)
        studies = {k: process(seq, views, n, seat, cohort) for k, n in sizes.items() if n <= length}
        rows.append(
            dict(
                **meta,
                length=length,
                split=primary["split"] if primary else "control",
                signals=signals,
                study=studies,
            )
        )
        if len(rows) % 50 == 0:
            print(cohort, len(rows), flush=True)
    if cohort == MIX and original or any(any(x.values()) for x in by_group.values()):
        raise ValueError("Missing or different archived observations")
    return rows


def collect():
    rows = []
    cols = schema(D)["columns"]
    for name in COHORTS:
        data = collect_cohort(name, cols)
        print(
            "done",
            name,
            len(data),
            len({r["group"] for r in data}),
            sum(r["length"] for r in data),
            flush=True,
        )
        rows.extend(data)
        gc.collect()
    write(DATASET, rows)


if __name__ == "__main__":
    collect()
