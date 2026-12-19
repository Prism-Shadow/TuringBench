"""Replay anonymised Wikispeedia clicks and execute fitted policies on its archived graph."""

from __future__ import annotations

import re
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import unquote

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from .common import RAW, rng, row, summarize, write

BACK = -1
STOP = -2
HORIZON = 12


class Graph:
    def __init__(self):
        with tarfile.open(RAW / "wiki.tgz") as t:

            def lines(file):
                path = "wikispeedia_paths-and-graph/" + file
                for line in t.extractfile(path):
                    if not line.strip() or line.startswith(b"#"):
                        continue
                    yield line.rstrip(b"\r\n").decode().split("\t")

            names = [r[0] for r in lines("articles.tsv")]
            self.idx = {v: i for i, v in enumerate(names)}
            self.words = [
                set(re.findall(r"[a-z]{3,}", unquote(s).lower())) - {"the", "and", "for"} for s in names
            ]
            self.category = defaultdict(set)
            for name, cat in lines("categories.tsv"):
                if name in self.idx:
                    self.category[self.idx[name]].add(cat.split(".")[1])
            adj = defaultdict(set)
            for src, target in lines("links.tsv"):
                adj[self.idx[src]].add(self.idx[target])
            self.out = [sorted(adj[i]) for i in range(len(names))]
            self.degree = np.log1p([len(v) for v in self.out]) / 5
            self.distance = (
                np.frombuffer(
                    "".join(s[0] for s in lines("shortest-path-distance-matrix.txt")).encode(), dtype=np.uint8
                ).reshape(len(names), -1)
                - 48
            )
            self.distance[self.distance > 9] = 10
            self.logs = []
            for finished in (True, False):
                name = "paths_finished.tsv" if finished else "paths_unfinished.tsv"
                for ix, fields in enumerate(lines(name)):
                    user, ts, _, clicks = fields[:4]
                    raw = clicks.split(";")
                    if len(raw) < 2:
                        continue
                    target = raw[-1] if finished else fields[4]
                    try:
                        path = [self.idx[v] if v != "<" else BACK for v in raw]
                        goal = self.idx[target]
                    except KeyError:
                        continue
                    if path[0] < 0 or path[0] == goal or self.distance[path[0], goal] >= 10:
                        continue
                    history = [path[0]]
                    for dest in path[1 : 1 + HORIZON]:
                        if dest == BACK:
                            if len(history) < 2:
                                break
                            history.pop()
                        elif dest in self.out[history[-1]]:
                            history.append(dest)
                        else:
                            break
                    else:
                        if len(path) <= HORIZON and not finished:
                            path.append(STOP)
                        self.logs.append((user, path, goal, int(ts), name, ix))

    def options(self, memory, visited, goal, step, oracle):
        current = memory[-1]
        choices = list(self.out[current])
        if len(memory) > 1:
            choices.append(BACK)
        # Human pool is conditioned on at least one recorded click.
        if step > 0 or not choices:
            choices.append(STOP)
        feats = []
        for v in choices:
            w = current if v == STOP else memory[-2] if v == BACK else v
            a = [
                v == goal,
                v == BACK,
                v == STOP,
                (v == STOP) * step / HORIZON,
                v >= 0 and v in visited,
                self.degree[w] if v >= 0 else 0,
                bool(self.category[w] & self.category[goal]) if v >= 0 else False,
                bool(self.words[w] & self.words[goal]) if v >= 0 else False,
                (v == BACK) * (1 - self.degree[current]),
            ]
            if oracle:
                a.append(float(self.distance[current, goal]) - float(self.distance[w, goal]))
            feats.append(a)
        return choices, np.asarray(feats, dtype=np.float64)

    def profile(self, path, goal):
        memory, seen = [path[0]], {path[0]}
        hops = []
        for a in path[1 : 1 + HORIZON]:
            if a == STOP:
                break
            if a == BACK:
                memory.pop()
            else:
                if a not in self.out[memory[-1]]:
                    raise ValueError("Click outside graph")
                memory.append(a)
            node = memory[-1]
            hops.append(
                [
                    int(self.distance[node, goal]),
                    int(a == BACK),
                    int(node in seen),
                    len(self.out[node]),
                    int(bool(self.category[node] & self.category[goal])),
                ]
            )
            seen.add(node)
        return {"initial": int(self.distance[path[0], goal]), "hops": hops}

    def simulate(self, start, goal, case, beta, oracle):
        rnd = rng("route", case, oracle)
        memory, visited, path = [start], {start}, [start]
        for step in range(HORIZON):
            options, features = self.options(memory, visited, goal, step, oracle)
            a = rnd.choices(options, weights=softmax(features @ beta).tolist(), k=1)[0]
            if a == STOP:
                break
            path.append(a)
            if a == BACK:
                memory.pop()
            else:
                memory.append(a)
                visited.add(a)
            if memory[-1] == goal:
                break
        return self.profile(path, goal)


def fit(graph, rows):
    # Conditional logit likelihood, one softmax per observed choice set.
    values, target, sizes = [], [], []
    for r in rows:
        if r["split"] != "train" or int(r["case"][:6], 16) % 4:
            continue
        path, goal = r["path"], r["goal"]
        memory, visited = [path[0]], {path[0]}
        for i, act in enumerate(path[1 : 1 + HORIZON]):
            options, features = graph.options(memory, visited, goal, i, True)
            if act not in options:
                continue
            sizes.append(len(options))
            values.append(features)
            target.append(features[options.index(act)])
            if act == BACK:
                memory.pop()
            elif act >= 0:
                memory.append(act)
                visited.add(act)
    x = np.concatenate(values)
    base = np.cumsum([0] + sizes[:-1])
    goal = np.sum(target, axis=0)

    def solve(oracle):
        z = x if oracle else np.ascontiguousarray(x[:, :-1])
        obs = goal[: z.shape[1]]

        def objective(w):
            y = np.exp(np.clip(z @ w, -100, 100))
            normalizer = np.add.reduceat(y, base)
            value = np.log(normalizer).sum() - obs @ w + 0.5 * (w @ w)
            grad = z.T @ (y / np.repeat(normalizer, sizes)) - obs + w
            return value, grad

        sol = minimize(objective, np.zeros(len(obs)), jac=True, method="L-BFGS-B")
        if not sol.success:
            raise RuntimeError(sol.message)
        print("navigation fit", len(sizes), "oracle", oracle, sol.x.round(3), flush=True)
        return sol.x

    return solve(False), solve(True)


def pairs():
    graph = Graph()
    rng("nav").shuffle(graph.logs)
    quota = Counter()
    selected, tasks = [], set()
    for user, path, goal, ts, name, ix in graph.logs:
        if quota[user] or (path[0], goal) in tasks:
            continue
        selected.append(
            row(
                "browser-exploration",
                "wiki.tgz",
                f"{name}/{ix}",
                "wiki:" + user,
                graph.profile(path, goal),
                year=datetime.fromtimestamp(ts, timezone.utc).year,
                goal=goal,
                path=path,
            )
        )
        quota[user] += 1
        tasks.add((path[0], goal))
        if len(selected) >= 8200:
            break
    beta, assist = fit(graph, selected)
    for r in selected:
        path, goal = r.pop("path"), r.pop("goal")
        args = (path[0], goal, r["case"])
        yield dict(
            r,
            ai=graph.simulate(*args, beta, False),
            model="click-logit",
            alternative=graph.simulate(*args, assist, True),
            alt_model="distance-informed-logit",
        )


if __name__ == "__main__":
    jobs = list(pairs())
    summarize(jobs)
    write("work/navigation.jsonl.gz", jobs)
