"""Offline analysis of pre-existing, paired human/model behaviour. No game code or assets."""

from __future__ import annotations

import hashlib
import pickle
from collections import Counter, defaultdict

import numpy as np

from .common import RAW, row, summarize, uid, write
from .landscape import grid


class _Record:
    """Data-only stand-in for all named objects in the pinned historical pandas archive."""

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, data):
        self.data = data


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        # Never import or instantiate anything named by the file.
        return _Record


def game_columns():
    path = RAW / "coop.pkl"
    with path.open("rb") as fh:
        h = hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\0")
        for part in iter(lambda: fh.read(2**20), b""):
            h.update(part)
        if h.hexdigest() != "fb0e8b98b63283155186380892c2959e883d466c":
            raise ValueError("Wrong game archive")
        fh.seek(0)
        archive = _Reader(fh).load().data["_data"].data
    result = {}
    allowed = {
        "model_type",
        "layout_name",
        "workerid_num",
        "player_index",
        "cur_gameloop",
        "round_num",
        "joint_action",
        "state",
        "next_state",
        "score",
        "reward",
    }
    for block, names in zip(archive[1], archive[2]):
        keys = names.args[1]["data"].data[-1]
        _, shape, kind, f_order, data = block.data
        if f_order or shape != (len(keys), 108859) or kind.args[0] not in {"O8", "f8", "i8"}:
            raise ValueError("Unsupported historical encoding")
        if kind.args[0] != "O8":
            data = np.frombuffer(data, dtype="<" + kind.args[0])
        for i, key in enumerate(keys):
            if key in allowed:
                result[key] = data[i * shape[1] : (i + 1) * shape[1]]
    return result


def action(m):
    if isinstance(m, str):
        if m.lower() == "interact":
            return "I"
        raise ValueError("Unexpected action")
    return {(0, 0): "W", (0, 1): "D", (0, -1): "U", (-1, 0): "L", (1, 0): "R"}[tuple(m)]


def player_view(c, indices, p):
    # One event contains self, teammate, adjacent teammate, stationary despite a directional input,
    # and a failed move with unchanged orientation. Distinguish facing a counter from failed motion.
    events = []
    for i in indices:
        joint = c["joint_action"][i]
        state, new = c["state"][i]["players"], c["next_state"][i]["players"]
        a, b = action(joint[p]), action(joint[1 - p])
        x, y = state[0]["position"]
        u, v = state[1]["position"]
        still = a in "UDLR" and state[p]["position"] == new[p]["position"]
        no_change = still and state[p]["orientation"] == new[p]["orientation"]
        events.append([a, b, int(abs(x - u) + abs(y - v) <= 2), int(still), int(no_change)])
    return dict(events=events)


def cooperation():
    c = game_columns()
    groups = defaultdict(list)
    for i, player in enumerate(c["workerid_num"]):
        groups[int(player), c["layout_name"][i], int(c["round_num"][i])].append(i)
    audit = Counter()
    for (pid, layout, run), ix in groups.items():
        ix.sort(key=lambda i: c["cur_gameloop"][i])
        if len(ix) < 100 or len({c["cur_gameloop"][i] for i in ix}) != len(ix):
            audit["short_or_duplicate_session"] += 1
            continue
        p = int(c["player_index"][ix[0]])
        if p not in (0, 1) or any(c["player_index"][i] != p for i in ix):
            raise ValueError("inconsistent participant position")
        model = c["model_type"][ix[0]]
        if model not in ("pbt", "ppo_sp", "ppo_bc"):
            audit["other_agent"] += 1
            continue
        yield row(
            "game-cooperation",
            "coop.pkl",
            uid(pid, layout, run),
            f"coop:{pid}",
            player_view(c, ix, p),
            year=2019,
            model=model,
            ai=player_view(c, ix, 1 - p),
            condition=layout,
            team_score=int(max(c["score"][i] for i in ix)),
        )
    print("cooperation exclusions", audit, flush=True)


if __name__ == "__main__":
    records = list(grid()) + list(cooperation())
    summarize(records)
    print(Counter(r["model"] for r in records))
    write("work/games.jsonl.gz", records)
