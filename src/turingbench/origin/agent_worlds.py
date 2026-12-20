"""Closed-loop offline choices on the original link graph and experimental reward fields."""

from __future__ import annotations

import math
import time
from statistics import mean

import numpy as np

from .agent_inputs import ALPHA, GRID, NAV, graph_context
from .agent_policy import OUTPUT, stamp
from .catalog import matrix, schema
from .common import read, uid, write
from .navigation import BACK, HORIZON, STOP

K = 16


class Session:
    def __init__(self, policy, d, smoke):
        self.policy = policy
        self.variant = getattr(policy, "variant", None)
        self.start = time.perf_counter()
        self.smoke = smoke
        self.d = d
        if not smoke:
            spec = [d, schema(d)["sha256"]]
            if self.variant is not None:
                spec.append(self.variant)
            self.directory = OUTPUT / stamp(policy.name, spec)
            self.directory.mkdir(exist_ok=True, parents=True)

    def decide(self, name, requests):
        if not requests:
            return []
        if self.smoke:
            return self.policy(requests)
        path = self.directory / (name + ".jsonl.gz")
        sigs = [uid(v) for v in requests]
        if not path.exists():
            values = self.policy(requests)
            write(path, (dict(request=k, **v) for k, v in zip(sigs, values, strict=True)))
        out = list(read(path))
        if [v.pop("request") for v in out] != sigs:
            raise ValueError("Invalidated sequence of prompts")
        print(
            self.policy.name,
            self.d,
            name,
            len(requests),
            round(time.perf_counter() - self.start, 1),
            flush=True,
        )
        return out

    def save(self, rows):
        if not self.smoke:
            key = self.policy.name + ("-" + self.variant if self.variant is not None else "")
            write(sequence_path(self.d, key), rows)


def sequence_path(d, name):
    return OUTPUT / (name + "-" + d + ".jsonl.gz")


def title_list(graph, vectors, current, goal):
    links = graph.out[current]
    if not links:
        return []
    similarity = vectors[links] @ vectors[goal]
    top = [links[i] for i in np.argsort(-similarity, kind="stable")[:K]]
    if goal in links and goal not in top:
        top[-1] = goal
    return top


def routes(graph, vs):
    keys = {r["case"]: r for r in matrix(NAV, ["test"])}
    lookup = {r["locator"]: r for r in read("work/navigation.jsonl.gz") if r["case"] in keys}
    selected = []
    for _, path, goal, _, filename, index in graph.logs:
        locator = f"{filename}/{index}"
        if locator not in lookup:
            continue
        obs = lookup.pop(locator)
        key = obs["case"]
        r = keys.pop(key)
        if graph.profile(path, goal) != obs["human"] or r["group"] != obs["group"]:
            raise ValueError("Original route mismatch")
        start = path[0]
        primary = title_list(graph, vs, start, goal)
        if not primary:
            raise ValueError("No outgoing link")
        # Reporting only. Do not reveal past or future human choices to either policy.
        memory = [start]
        visible = []
        for action in path[1 : HORIZON + 1]:
            if action == STOP:
                break
            if action == BACK:
                memory.pop()
                visible.append(True)
            else:
                visible.append(action in title_list(graph, vs, memory[-1], goal))
                memory.append(action)
        # Semantic-only control receives the same shortlist at every node it visits.
        greedy = [start]
        for _ in range(HORIZON):
            menu = title_list(graph, vs, greedy[-1], goal)
            if not menu:
                break
            chosen = goal if goal in menu else next((q for q in menu if q not in greedy), menu[0])
            greedy.append(chosen)
            if chosen == goal:
                break
        selected.append(
            dict(
                case=key,
                goal=goal,
                history=[start],
                trace=[],
                visited=[start],
                done=False,
                original_degree=len(graph.out[start]),
                first_visible=int(path[1] in primary),
                route_visible=int(all(visible)),
                move_visibility=mean(visible),
                greedy=graph.profile(greedy, goal),
                diagnostics=[],
            )
        )
    if keys or lookup:
        raise ValueError("Missing navigation tasks")
    return sorted(selected, key=lambda v: v["case"])


def nav(policy, smoke=False):
    session = Session(policy, NAV, smoke)
    graph, names, features = graph_context()
    data = routes(graph, features)
    print(
        "navigation",
        len(data),
        "human first click available",
        mean(r["first_visible"] for r in data),
        flush=True,
    )
    for turn in range(HORIZON):
        active = [v for v in data if not v["done"]]
        if not active:
            break
        questions, menu = [], []
        for s in active:
            goal = s["goal"]
            current = s["history"][-1]
            options = title_list(graph, features, current, goal)
            labels = ["go to " + names[j] for j in options]
            if len(s["history"]) > 1:
                options.append(BACK)
                labels.append("back to " + names[s["history"][-2]])
            if turn:
                options.append(STOP)
                labels.append("give up")
            menu.append(options)
            visited = " -> ".join(names[j] for j in s["visited"])
            body = (
                f"Find a short path to the encyclopedia page '{names[goal]}' by following a link. "
                f"{HORIZON - turn} moves remain. Route so far: {visited}. Current page: {names[current]}. "
                "Which action is most likely to get you to the target quickly?"
            )
            questions.append(dict(case=s["case"], index=turn, options=labels, text=body))
        for s, opts, reply in zip(active, menu, session.decide(f"action-{turn}", questions), strict=True):
            target = opts[reply["choice"]]
            s["diagnostics"].append([len(opts), reply["mass"], reply["agrees"]])
            s["trace"].append(target)
            if target == STOP:
                s["done"] = True
                continue
            if target == BACK:
                s["history"].pop()
            else:
                if target not in graph.out[s["history"][-1]]:
                    raise ValueError("Invalid graph action")
                s["history"].append(target)
            s["visited"].append(s["history"][-1])
            s["done"] = s["history"][-1] == s["goal"]
    results = []
    for s in data:
        outcome = graph.profile([s["visited"][0]] + s["trace"], s["goal"])
        results.append(
            dict(
                case=s["case"],
                generated=outcome,
                semantic=s["greedy"],
                choices=s["diagnostics"],
                degree=s["original_degree"],
                visible=s["first_visible"],
                complete=s["route_visible"],
                visible_share=s["move_visibility"],
            )
        )
    session.save(results)
    return results


def transform(tile, mirror):
    if not 0 <= tile < 121:
        raise ValueError("Tile outside surface")
    return 120 - int(tile) if mirror else int(tile)


def feedback(r, i, current):
    raw = math.floor(r["field"][current] + r["noise"][i] + 0.5)
    answer = max(0, math.floor(raw * r["scale"] / 100 + 5.5))
    if current == r["actions"][i] and answer != r["displayed"][i]:
        raise ValueError("Wrong feedback")
    return answer


def grid_task(s, move, axis):
    r = s["task"]
    objective = (
        "maximize the AVERAGE score over all choices"
        if r["target"] == "mean"
        else "get the SINGLE HIGHEST score over all choices"
    )
    history = []
    for j, tile in enumerate(s["path"]):
        x, y = divmod(transform(tile, s["mirror"]), 11)
        history.append(f"{ALPHA[x]}{ALPHA[y]}={feedback(r, j, tile)}")
    instruction = (
        "Choose a row for the next tile."
        if axis == 0
        else "You chose row " + ALPHA[s["x"]] + ". Choose the column for that tile."
    )
    text = (
        "Search an 11 by 11 grid for rewards. Rows A through K go top to bottom. Columns A through K go left to right. "
        "Nearby tiles can have similar rewards, and feedback is noisy. You may revisit tiles. "
        f"Your goal is to {objective}. Choices remaining including this one: {len(r['actions']) - move - 1}. "
        "All previous observations (row then column) in time order: "
        + ", ".join(history)
        + ". "
        + instruction
    )
    return dict(
        case=r["subject"]["case"],
        index=2 * move + axis,
        text=text,
        options=[("row " if not axis else "column ") + c for c in ALPHA[:11]],
    )


def grid(policy, smoke=False):
    from .landscape import POSITIONS, cases, surfaces, utility

    session = Session(policy, GRID, smoke)
    keys = {r["case"]: r["group"] for r in matrix(GRID, ["test"])}
    data = [r for r in cases(surfaces()) if r["subject"]["split"] == "test"]
    if {r["subject"]["case"]: r["subject"]["group"] for r in data} != keys:
        raise ValueError("Wrong exploration holdout")
    active = [dict(task=r, path=[int(r["actions"][0])], mirror=m, choices=[]) for r in data for m in range(2)]
    for t in range(max(len(s["task"]["actions"]) for s in active) - 1):
        playing = [s for s in active if t + 1 < len(s["task"]["actions"])]
        for j in range(2):
            actions = session.decide(f"move-{t}-{j}", [grid_task(s, t, j) for s in playing])
            for s, step in zip(playing, actions, strict=True):
                s["choices"].append([11, step["mass"], step["agrees"]])
                if j == 0:
                    s["x"] = step["choice"]
                else:
                    cell = transform(11 * s["x"] + step["choice"], s["mirror"])
                    s["path"].append(cell)
    output = []
    for s in active:
        r = s["task"]
        a = np.asarray(s["path"])
        if len(a) != len(r["actions"]) or a[0] != r["actions"][0]:
            raise ValueError("Unequal action counts or first tile")
        output.append(
            dict(
                case=r["subject"]["case"],
                map=f"{r['kind']}_{r['env']}",
                target=r["target"],
                mirror=s["mirror"],
                choices=s["choices"],
                generated=dict(points=POSITIONS[a].tolist()),
                baseline=utility(r, r["actions"]),
                reward=utility(r, a),
            )
        )
    print("grid", len(output) // 2, "episodes", len(output), "traces", flush=True)
    session.save(output)
    return output
