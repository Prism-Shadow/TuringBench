"""Post hoc controls for the unreversed middle letter in odd-sized action menus."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import permutations
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import softmax

from . import actions, agent_worlds, choice_shared
from .agent_inputs import GRID, HOME, POLICIES, PROMPTS, PUBLIC, TYPING
from .agent_policy import Policy, format_choice, prepare, revision, stamp
from .agent_study import records
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import read, uid, write
from .metrics import paired

VERSION = "order-v2-" + choice_shared.VERSION
CHECKS = (0, 39, 79)
GRID_MODES = ("cycle", "literal")
OUT = DATA / "choice-order"
TMP = HOME / "choice-order"


def orders(job, mode):
    n = len(job["options"])
    if mode == "cycle" and n == 11:
        perm = prepare(job)[0][0]
        return [perm[i:] + perm[:i] for i in range(n)]
    if mode == "literal" and n == 11:
        return [list(range(n))]
    if mode == "typing" and n == 3:
        return [list(p) for p in permutations(range(n))]
    raise ValueError("Mismatched action menu")


def vote(orders, scores, middle=False):
    n = len(orders[0])
    lp = np.asarray(scores, float)[:, :n]
    if lp.shape != (len(orders), n) or not np.isfinite(lp).all():
        raise ValueError("Invalid score array")
    offsets = np.argsort(orders, axis=1)
    aligned = np.take_along_axis(lp, offsets, axis=1)
    totals = np.exp(lp).sum(1)
    if np.max(totals) > 1.00001 or np.min(totals) < 0:
        raise ValueError("Impossible legal letter mass")
    prob = softmax(aligned.mean(axis=0))
    winners = aligned.argmax(axis=1)
    consensus = Counter(winners).most_common(1)[0][1] / len(winners)
    result = dict(choice=int(prob.argmax()), mass=float(totals.mean()), agrees=consensus)
    if middle:
        if n != 3 or len({tuple(r) for r in orders}) != 6:
            raise ValueError("Need all permutations")
        mid = np.array(orders)[:, 1]
        result["by_middle"] = [int(aligned[mid == i].mean(axis=0).argmax()) for i in range(n)]
        result["prob"] = np.round(prob, 8).tolist()
    return result


def choose(policy, rows, mode):
    layouts = [orders(r, mode) for r in rows]
    msgs = [
        format_choice(r["text"], r["options"], p) for r, ps in zip(rows, layouts, strict=True) for p in ps
    ]
    outputs = policy.scores(msgs)
    if len(outputs) != len(msgs):
        raise ValueError("Missing score")
    pos = 0
    for ps in layouts:
        yield vote(ps, outputs[pos : pos + len(ps)], mode == "typing")
        pos += len(ps)


def validation_path(name, index):
    return TMP / f"{VERSION}-{name}-audit-{index}.jsonl.gz"


def audit_shared(policy, jobs, layouts, scores):
    index = jobs[0]["index"]
    chosen = np.linspace(0, len(jobs) - 1, 16, dtype=int).tolist()
    msgs = [format_choice(jobs[j]["text"], jobs[j]["options"], p) for j in chosen for p in layouts[j]]
    direct = np.asarray(policy.scores(msgs))[:, :11].reshape(len(chosen), 11, 11)
    records = []
    for j, normal in zip(chosen, direct, strict=True):
        records.append(
            dict(
                index=index,
                example=j,
                orders=layouts[j],
                regular=normal.tolist(),
                shared=scores[j][:, :11].tolist(),
            )
        )
    write(validation_path(policy.name, index), records)
    check = discrepancy(records)
    print("Independent grid checks", policy.name, index, check, flush=True)


def discrepancy(records):
    total = []
    same = []
    variation = []
    gaps = []
    for row in records:
        r, q = [np.asarray(row[x], float) for x in ("regular", "shared")]
        orders = np.asarray(row["orders"])
        if r.shape != q.shape or r.shape != (11, 11) or orders.shape != r.shape:
            raise ValueError("Expected eleven suffixes and letters")
        if any(
            np.any(np.sort(orders, axis=axis) != np.arange(11).reshape((1, 11) if axis else (11, 1)))
            for axis in (0, 1)
        ):
            raise ValueError("Unbalanced letter positions")
        u, v = [vote(orders, x) for x in (r, q)]
        same.append(u["choice"] == v["choice"])
        total.append(abs(u["mass"] - v["mass"]))
        variation.extend((np.abs(softmax(r, axis=1) - softmax(q, axis=1)).sum(axis=1) * 0.5).tolist())
        for x in (r, q):
            mapped = np.take_along_axis(x, np.argsort(orders, axis=1), axis=1)
            winner = np.sort(mapped.mean(axis=0))
            gaps.append(float(winner[-1] - winner[-2]))
    return dict(
        n=len(same),
        same=sum(same),
        menus=len(variation),
        mean_tv=mean(variation),
        max_tv=max(variation),
        mean_abs_mass_change=mean(total),
        smallest_lead=min(gaps),
    )


def verify_shared(name):
    rows = list(read(OUT / ("audit-" + name + ".jsonl.gz")))
    if len(rows) != 16 * len(CHECKS) or len({(r["index"], r["example"]) for r in rows}) != len(rows):
        raise ValueError("Incomplete grid audit")
    table = {"all": discrepancy(rows)}
    for i in CHECKS:
        chosen = [r for r in rows if r["index"] == i]
        if len(chosen) != 16:
            raise ValueError("Missing action comparison")
        table[str(i)] = discrepancy(chosen)
    return table


class GridPolicy:
    def __init__(self, policy, mode):
        if mode not in GRID_MODES:
            raise ValueError("Unrecognized presentation")
        self.policy = policy
        self.mode = mode
        self.variant = VERSION + "-" + mode
        self.name = policy.name

    def __call__(self, jobs):
        if self.mode != "cycle" or not isinstance(self.policy, Policy):
            return list(choose(self.policy, jobs, self.mode))
        layouts = [orders(r, self.mode) for r in jobs]
        scores = choice_shared.score(self.policy, jobs, layouts)
        if jobs[0]["index"] in CHECKS:
            audit_shared(self.policy, jobs, layouts, scores)
        return [vote(p, x) for p, x in zip(layouts, scores, strict=True)]


def typing_queries():
    unique = {}
    lookup = {}
    for r in read(PROMPTS):
        if r["domain"] != TYPING:
            continue
        key = uid("typing", r["text"], r["options"])
        item = {k: r[k] for k in ("options", "text")}
        address = r["case"], r["index"]
        if unique.setdefault(key, item) != item or address in lookup:
            raise ValueError("Duplicate or colliding observation")
        lookup[address] = (key, prepare(r)[0][0][1], r["actual"])
    return unique, lookup


def typed_path(m):
    return TMP / (m + ".jsonl.gz")


def typed(policy):
    start = perf_counter()
    unique, _ = typing_queries()
    print(len(unique), "distinct visible questions", flush=True)
    labels = sorted(unique)
    key = stamp(policy.name, [VERSION, "typing", labels])

    def records_out():
        for i in range(0, len(labels), 256):
            selected = labels[i : i + 256]
            jobs = [unique[k] for k in selected]
            decisions = choose(policy, jobs, "typing")
            for k, out in zip(selected, decisions, strict=True):
                yield dict(key=k, version=key, answer=out)
            print(i + len(selected), len(labels), round(perf_counter() - start, 1), flush=True)

    write(typed_path(policy.name), records_out())


def typing_package():
    unique, lookup = typing_queries()
    labels = sorted(unique)
    # The published question numbers denote identical visible prompts, without publishing any chat content.
    index = {k: i for i, k in enumerate(labels)}
    for name in POLICIES:
        tag = stamp(name, [VERSION, "typing", labels])

        def values():
            for label, r in zip(labels, read(typed_path(name)), strict=True):
                if r["key"] != label or r["version"] != tag:
                    raise ValueError("Unmatched question")
                yield r["answer"]

        write(OUT / ("answers-" + name + ".jsonl.gz"), values())

    for r in records(TYPING):
        refs = []
        for e in r["decisions"]["main"]:
            key, middle, actual = lookup.pop((r["case"], e["index"]))
            if e["actual"] != actual:
                raise ValueError("Wrong first error")
            refs.append([index[key], middle])
        yield dict(case=r["case"], items=refs)
    if lookup:
        raise ValueError("Orphan typing tasks")


def grid_package():
    stores = {}
    for m in POLICIES:
        for mode in GRID_MODES:
            path = agent_worlds.sequence_path(GRID, m + "-" + VERSION + "-" + mode)
            groups = defaultdict(list)
            for r in read(path):
                groups[r["case"]].append(r)
            stores[m, mode] = groups
    for r in records(GRID):
        score = r["score"]
        results = {m: {} for m in POLICIES}
        for (m, mode), lookup in stores.items():
            traces = lookup.pop(r["case"])
            if [a["mirror"] for a in traces] != [0, 1] or any(
                (a["map"], a["target"], a["baseline"]) != (score["map"], score["target"], score["baseline"])
                for a in traces
            ):
                raise ValueError("Changed grid tasks")
            points = [a["generated"]["points"] for a in traces]
            if points[0][0] != points[1][0] or len(points[0]) != len(points[1]):
                raise ValueError("Orientation mismatch")
            steps = [s for a in traces for s in a["choices"]]
            if len(steps) != 4 * (len(points[0]) - 1):
                raise ValueError("Unfinished episode")
            results[m][mode] = dict(
                reward=[a["reward"] for a in traces],
                repeat=[float(actions.grid(a["generated"])["search_repeat"]) for a in traces],
                literal_match=mean(int(x == y) for x, y in list(zip(*points, strict=True))[1:]),
                decisions=len(steps),
                mass=mean(s[1] for s in steps),
                consensus=mean(s[2] for s in steps),
            )
        yield dict(case=r["case"], results=results)
    if any(stores.values()):
        raise ValueError("Unmatched simulation")


def package():
    write(OUT / (TYPING + ".jsonl.gz"), typing_package())
    write(OUT / (GRID + ".jsonl.gz"), grid_package())
    for m in POLICIES:
        write(OUT / ("audit-" + m + ".jsonl.gz"), (r for i in CHECKS for r in read(validation_path(m, i))))
        verify_shared(m)
    files = [GRID, TYPING, *[key + m for m in POLICIES for key in ("answers-", "audit-")]]
    save_json(
        OUT / "index.json",
        dict(
            version=VERSION,
            models={m: revision(m) for m in POLICIES},
            files={d: sha256(OUT / (d + ".jsonl.gz")) for d in files},
            base={d: sha256(PUBLIC / (d + ".jsonl.gz")) for d in (GRID, TYPING)},
        ),
    )


def aligned(d):
    for r, q in zip(records(d), read(OUT / (d + ".jsonl.gz")), strict=True):
        if r["case"] != q["case"]:
            raise ValueError("Wrong account")
        yield r, q


def interval_summary(groups, ref, value, key):
    a = paired(groups, ref, value, key, draws=2000, tests=False)
    return dict(
        groups=a["groups"],
        n=a["n"],
        base=a["human"],
        current=a["ai"],
        diff=a["diff"],
        interval=a.get("interval"),
    )


def typing_metrics(name, rows, answers):
    windows, events, groups = [], [], []
    qids = set()
    for r, q in rows:
        groups.append(r["group"])
        scores = []
        for e, (idx, middle) in zip(r["decisions"]["main"], q["items"], strict=True):
            if not 0 <= idx < len(answers) or not 0 <= middle < 3:
                raise ValueError("Invalid answer key")
            qids.add(idx)
            y = e["actual"]
            old = e["forecasts"][name]
            new = answers[idx]
            mid = new["by_middle"]
            if (
                len(mid) != 3
                or new["choice"] != int(np.argmax(new["prob"]))
                and max(new["prob"]) - new["prob"][new["choice"]] > 1e-7
            ):
                raise ValueError("Malformed full-order prediction")
            brier = lambda probs: sum((p - int(i == y)) ** 2 for i, p in enumerate(probs))
            scores.append(
                [
                    old["choice"] == y,
                    new["choice"] == y,
                    e["baseline"] == y,
                    brier(old["prob"]),
                    brier(new["prob"]),
                ]
            )
            events.append(
                (
                    idx,
                    e["index"],
                    y,
                    middle,
                    old["choice"],
                    new["choice"],
                    mid[middle] == old["choice"],
                    len(set(mid)) == 1,
                )
            )
        windows.append(np.mean(scores, axis=0))
    if len(qids) != len(answers):
        raise ValueError("Missing distinct prompts")
    old, new, baseline, b1, b2 = np.asarray(windows).T
    ids, step, y, center, previous, current, reproduces, invariant = np.asarray(events).T
    first = step == 0
    if len(set(ids[first])) != 1:
        raise ValueError("First step must be identical")
    counts = lambda x: np.bincount(x, minlength=3).tolist()
    return dict(
        actions=len(events),
        questions=len(answers),
        accuracy=interval_summary(groups, old, new, (name, "typing")),
        simple=float(np.mean(baseline)),
        brier_sum=[float(np.mean(b1)), float(np.mean(b2))],
        changed=float(np.mean(previous != current)),
        middle_invariant=float(invariant.mean()),
        replicated=float(reproduces.mean()),
        unique_invariant=mean(int(len(set(v["by_middle"])) == 1) for v in answers),
        first=dict(
            question=answers[int(ids[first][0])],
            observed=counts(y[first]),
            prior=counts(previous[first]),
            new=counts(current[first]),
            by_center=[counts(previous[first & (center == i)]) for i in range(3)],
        ),
    )


def grid_metrics(name, mode, target, rows):
    selected = [(r, q["results"][name][mode]) for r, q in rows if r["score"]["target"] == target]
    traces = [q for _, q in selected]
    n = sum(t["decisions"] for t in traces)
    result = dict(
        episodes=len(traces),
        decisions=n,
        mass=sum(t["mass"] * t["decisions"] for t in traces) / n,
        consensus=sum(t["consensus"] * t["decisions"] for t in traces) / n,
        repeat=mean(mean(t["repeat"]) for t in traces),
        same_cell=mean(t["literal_match"] for t in traces),
        original=mean(t["reward"][0] for t in traces),
        mirror=mean(t["reward"][1] for t in traces),
    )
    current = [mean(v["reward"]) for v in traces]
    prior = [mean(r["score"][name]) for r, _ in selected]
    human = [r["score"]["baseline"] for r, _ in selected]
    for k in ("group", "map"):
        groups = [r["group"] if k == "group" else r["score"]["map"] for r, _ in selected]
        result[k] = {
            label: interval_summary(groups, x, current, ("order", target, k))
            for label, x in (("prior", prior), ("human", human))
        }
    return result


def summary():
    specs = load_json(OUT / "index.json")
    if specs["version"] != VERSION or specs["models"] != {m: revision(m) for m in POLICIES}:
        raise ValueError("Changed order study")
    for folder, scope in [(OUT, "files"), (PUBLIC, "base")]:
        for d, sig in specs[scope].items():
            if sha256(folder / (d + ".jsonl.gz")) != sig:
                raise ValueError("Changed order measurements")
    typing = list(aligned(TYPING))
    grid = list(aligned(GRID))
    result = {}
    for m in POLICIES:
        answers = list(read(OUT / ("answers-" + m + ".jsonl.gz")))
        result[m] = dict(
            typing=typing_metrics(m, typing, answers),
            calculation=verify_shared(m),
            grid={mode: {t: grid_metrics(m, mode, t, grid) for t in ("best", "mean")} for mode in GRID_MODES},
        )
    save_json(RESULTS / "choice-order.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*POLICIES, "package", "summary", "smoke"))
    args = parser.parse_args()
    if args.stage == "summary":
        summary()
    elif args.stage == "package":
        package()
    elif args.stage == "smoke":
        print("typing", list(map(len, typing_queries())))
    else:
        policy = Policy(args.stage)
        typed(policy)
        for mode in GRID_MODES:
            agent_worlds.grid(GridPolicy(policy, mode))
