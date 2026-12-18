"""Joint outcomes, responses to blocked motion, and external false alarms by team."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from . import team_responses as follow
from . import team_scores, teams
from .catalog import save_json, schema, sha256
from .common import read, uid
from .metrics import interval, weights

OBSERVED = teams.FOLDER / "cooperation.json"
ASSESSMENT = teams.FOLDER / "assessment.json"
DRAWS = 1000


def population():
    points = list(read(teams.DATASET))
    followup = {r["case"]: r for r in read(follow.TARGET)}
    ref = {r["case"]: r for r in teams.matrix(teams.D)}
    hh = {r["case"]: r for r in read(teams.DATA / "game-cooperation-stress.jsonl.gz")}
    counters = defaultdict(Counter)
    for r in hh.values():
        counters[r["group"]][tuple(r["x"])] += 1
    config = schema(teams.D)
    n = config["columns"].index("n_events")
    seen = set()
    for row in points:
        cohort, case, group = row["cohort"], row["case"], row["group"]
        if cohort not in teams.COHORTS or case in seen or row["seat"] not in (0, 1):
            raise ValueError("Unknown or duplicate game")
        seen.add(case)
        if cohort == teams.MIX:
            item = ref.pop(case)
            if row["split"] != item["split"] or item["group"] != group or item["model"] != row["policy"]:
                raise ValueError("Changed mixed game")
        elif row["split"] != "control" or row["policy"] != cohort or row["seat"] != 0:
            raise ValueError("Invalid human control")
        if (row["split"] in ("test", "control")) != bool(row["signals"]):
            raise ValueError("Detection must exclude training, development and calibration records")
        if cohort == teams.HH19:
            if hh[case]["group"] != group or hh[case]["x"] != row["signals"]["full"][0]:
                raise ValueError("Different leader")
            for x in row["signals"]["full"]:
                counters[group][tuple(x)] -= 1
        length = min(400, row["length"])
        if row["signals"] and not {"full", "no_op"} <= row["signals"].keys():
            raise ValueError("Missing original reading")
        for view, pair in row["signals"].items():
            if (
                view not in teams.SHAPES
                or len(pair) != 2
                or any(len(v) != len(config["columns"]) for v in pair)
            ):
                raise ValueError("Assumed two player views")
            if pair[0][n] != pair[1][n]:
                raise ValueError("Unmatched lengths")
            if view == "active":
                if not 30 <= pair[0][n] <= 80:
                    raise ValueError("Incorrect aligned window")
            elif pair[0][n] != (100 if view == "early" else length):
                raise ValueError("Unexpected step count")
        wanted = {k: l for k, l in (("short", 100), ("common", 300), ("up_to_400", length)) if l <= length}
        if wanted != {k: v["n"] for k, v in row["study"].items()}:
            raise ValueError("Changed exposure")
        for k, z in row["study"].items():
            a, b = map(Counter, z["sides"])
            c = Counter(z["collision"])
            if (
                c["both_change"] + c["both_repeat"] + c["first_only"] + c["second_only"] != c["observable"]
                or c["first_only"] + c["both_repeat"] != a["repeated"]
                or c["second_only"] + c["both_repeat"] != b["repeated"]
                or not 0 <= c["observable"] <= c["episodes"] <= c["steps"] <= z["n"]
                or a["passed"] != b["received"]
                or b["passed"] != a["received"]
                or a["near"] != b["near"]
                or z["dual_wait"] > min(a["wait"], b["wait"])
                or z["n"] < max(a["wait"], b["wait"])
            ):
                raise ValueError("Inconsistent handoffs or responses")
        if "common" in row["study"]:
            z = followup.pop(case)
            check = Counter(z["conflict"])
            if check["episodes"] != row["study"]["common"]["collision"].get("episodes", 0):
                raise ValueError("Different event count")
            for kind in follow.CONDITIONS:
                y = Counter(z[kind])
                if y["episodes"] != y["censored"] + y["complete"]:
                    raise ValueError("Missing follow-up state")
                for field in ("move", "input", "immediate", "entered"):
                    if sum(t for k, t in y.items() if k.startswith(field + "_")) != y["complete"]:
                        raise ValueError("Incomplete endpoint")
            row["responses"] = z
    if ref or followup or any(any(z.values()) for z in counters.values()):
        raise ValueError("Incomplete historical observations")
    return points


class Bootstrap:
    """Multiple records from a team or a participant share a sampling multiplier."""

    def __init__(self, rows):
        self.labels, self.codes = np.unique([r["group"] for r in rows], return_inverse=True)
        self.count = len(rows)
        self.w = np.concatenate(list(weights(len(self.labels), DRAWS, uid("teams", self.labels.tolist()))))

    def draws(self, values):
        totals = np.bincount(self.codes, weights=values, minlength=len(self.labels))
        return self.w @ totals

    def ratio(self, num, den):
        n = np.asarray(num, float)
        d = np.asarray(den, float)
        if len(n) != self.count or len(d) != self.count or np.any(d < 0):
            raise ValueError("Different numerator and denominator")
        groups = len(set(self.codes[d > 0]))
        if not groups:
            return dict(numerator=0, denominator=0, groups=0, estimate=None)
        v = self.draws(n)
        w = self.draws(d)
        estimates = np.divide(v, w, out=np.full_like(v, np.nan), where=w > 0)
        return dict(
            numerator=int(n.sum()),
            denominator=int(d.sum()),
            groups=groups,
            estimate=float(n.sum() / d.sum()),
            interval=interval(estimates) if groups > 1 else None,
        )

    def prevalence(self, events):
        return self.ratio(events, [1] * self.count)

    def equal_layout(self, rows, measures):
        designs = sorted({r["layout"] for r in rows})
        stats = []
        draws = []
        for design in designs:
            take = np.array([r["layout"] == design for r in rows])
            count = self.draws(take.astype(float))
            columns = []
            for key in measures[0]:
                values = np.array([r[key] for r in measures])
                if not np.all(np.isfinite(values)):
                    raise ValueError("Missing measurement")
                x = self.draws(values * take)
                columns.append(np.divide(x, count, out=np.full_like(count, np.nan), where=count > 0))
            stats.append(
                dict(
                    layout=design,
                    n=int(take.sum()),
                    values={
                        k: float(np.mean([m[k] for m, a in zip(measures, take) if a])) for k in measures[0]
                    },
                )
            )
            draws.append(np.asarray(columns))
        dist = np.mean(draws, axis=0)
        means = {k: float(np.mean([s["values"][k] for s in stats])) for k in measures[0]}
        return dict(
            values=means, interval={k: interval(t) for k, t in zip(means, dist, strict=True)}, by_layout=stats
        ), dict(zip(means, dist, strict=True))


def suffix(pop, kind, boot):
    totals = [Counter(r["responses"][kind]) for r in pop]
    aggregate = sum(totals, Counter())
    out = dict(totals=aggregate)
    for what in ("immediate", "input", "move"):
        paired = []
        one = []
        two = []
        for counts in totals:
            a, b, c, d = [
                counts[what + "_" + t]
                for t in ("same_same", "same_different", "different_same", "different_different")
            ]
            paired.append(a + b + c + d)
            one.append(a + b)
            two.append(a + c)
        out[what] = dict(
            first=boot.ratio(one, paired),
            second=boot.ratio(two, paired),
            second_minus_first=boot.ratio(np.subtract(two, one), paired),
        )
    target = [t["complete"] - t["entered_separate"] for t in totals]
    out["arrival"] = {
        k: boot.ratio([t["entered_" + k] for t in totals], target) for k in ("first", "second", "empty")
    }
    return out


def overview(pop, window):
    boot = Bootstrap(pop)
    values = [r["study"][window] for r in pop]
    collisions = [Counter(r["collision"]) for r in values]
    left = [Counter(r["sides"][0]) for r in values]
    right = [Counter(r["sides"][1]) for r in values]
    den = [z["observable"] for z in collisions]
    obs = []
    for item, c, a, b in zip(values, collisions, left, right, strict=True):
        n = item["n"]
        sample = dict(
            episodes=c["episodes"],
            transfers=a["passed"] + b["passed"],
            dual_wait=item["dual_wait"] / n,
            any_conflict=int(c["episodes"] > 0),
            team_wait=(a["wait"] + b["wait"]) / (2 * n),
            blocked_near=(a["blocked_near"] + b["blocked_near"]) / (2 * n),
        )
        if pop[0]["cohort"] != teams.HH20:
            sample["deliveries"] = item["reward"] / 5
        obs.append(sample)
    stats, dist = boot.equal_layout(pop, obs)
    result = dict(
        sessions=len(pop),
        groups=len(boot.labels),
        transitions=sum(r["n"] for r in values),
        equal_layout=stats,
        collision_counts=sum(collisions, Counter()),
        first=sum(left, Counter()),
        second=sum(right, Counter()),
        repeat_first=boot.ratio([t["repeated"] for t in left], den),
        repeat_second=boot.ratio([t["repeated"] for t in right], den),
        repeat_gap=boot.ratio([b["repeated"] - a["repeated"] for a, b in zip(left, right)], den),
    )
    if window == "common":
        result["followup"] = {k: suffix(pop, k, boot) for k in follow.CONDITIONS}
    return result, dist


def observed():
    rows = population()
    reports = {}
    for key in teams.STOPS:
        populations = defaultdict(list)
        for row in rows:
            if key in row["study"]:
                populations[row["cohort"]].append(row)
                if row["cohort"] == teams.MIX:
                    populations[row["policy"]].append(row)
        out = {}
        baseline, ref = overview(populations[teams.HH19], key)
        out[teams.HH19] = baseline
        values = baseline["equal_layout"]["values"]
        for name, pop in sorted(populations.items()):
            if name == teams.HH19:
                continue
            data, dist = overview(pop, key)
            if name != teams.HH20:
                summary = data["equal_layout"]
                if [v["layout"] for v in summary["by_layout"]] != [
                    v["layout"] for v in baseline["equal_layout"]["by_layout"]
                ]:
                    raise ValueError("Different layouts")
                data["minus_double_human"] = {
                    k: dict(diff=summary["values"][k] - values[k], interval=interval(dist[k] - ref[k]))
                    for k in values
                }
            out[name] = data
            print(key, name, len(pop), data["collision_counts"]["episodes"], flush=True)
        reports[key] = out
    save_json(
        OBSERVED, dict(sessions=sha256(teams.DATASET), responses=sha256(follow.TARGET), reports=reports)
    )


def endpoint(x, engine, raw):
    from .classify import artifacts, input_flags
    from .decision import decide
    from .evidence import calibrated, score

    spec, ref, settings, _ = artifacts(teams.D)
    cal = settings[engine]
    value = raw[team_scores.key(x)]["margin"] if engine == "lora" else score(ref, x)
    p = calibrated(value, cal)
    outcome, flags = decide(cal, p, p, input_flags(x, spec, ref, settings))
    return dict(p=p, label=outcome, flags=flags)


def predictions(rows, engine, raw):
    for row in rows:
        if not row["signals"]:
            continue
        for side in (0, 1):
            y = int(row["cohort"] == teams.MIX and side == 1)
            scores = {k: endpoint(v[side], engine, raw) for k, v in row["signals"].items()}
            yield dict(
                case=row["case"], group=row["group"], cohort=row["cohort"], side=side, y=y, scores=scores
            )


def assessment(items, view):
    eligible = [r for r in items if view in r["scores"]]
    data = [r["scores"][view] for r in eligible]
    groups = defaultdict(list)
    for row, t in zip(eligible, data, strict=True):
        groups[row["group"]].append(t["label"])
    b = Bootstrap(eligible)
    return dict(
        n=len(data),
        groups=len(groups),
        sessions=len({r["case"] for r in eligible}),
        mean=float(np.mean([s["p"] for s in data])),
        as_model=b.prevalence([t["label"] == "model" for t in data]),
        as_human=b.prevalence([t["label"] == "human" for t in data]),
        uncertain=b.prevalence([t["label"] == "uncertain" for t in data]),
        groups_positive=sum("model" in v for v in groups.values()),
        by_seat=[
            dict(Counter(r["scores"][view]["label"] for r in eligible if r["side"] == s)) for s in range(2)
        ],
        notes=dict(Counter(k for t in data for k in t["flags"])),
    )


def multiple(items):
    groups = defaultdict(list)
    for row in items:
        groups[row["group"]].extend(t["label"] for t in row["scores"].values())
    events = [{t["label"] for t in row["scores"].values()} for row in items]
    counts = Counter(len(t["scores"]) for t in items)
    return dict(
        n=len(items),
        views={str(k): v for k, v in counts.items()},
        ever_positive=Bootstrap(items).prevalence(["model" in y for y in events]),
        opposite=Bootstrap(items).prevalence([{"model", "human"} <= y for y in events]),
        groups=len(groups),
        groups_positive=sum("model" in v for v in groups.values()),
    )


def earlier(rows, raw):
    """CPU rereading vs the original operating points. Equal vectors only."""
    from .predictions import replay

    old = replay(teams.D)
    result = defaultdict(list)
    for row in rows:
        if row["cohort"] == teams.HH19:
            origin = "hh2019"
        elif row["cohort"] == teams.MIX and row["split"] == "test" and row["length"] <= 400:
            origin = "mixed_test_max400"
        else:
            continue
        for x in row["signals"]["full"]:
            p = endpoint(x, "lora", old)
            q = endpoint(x, "lora", raw)
            result[origin].append((p["label"] != q["label"], abs(p["p"] - q["p"])))
    return {
        k: dict(
            n=len(v),
            changed=sum(t[0] for t in v),
            mean_abs=float(np.mean([t[1] for t in v])),
            max_abs=max(t[1] for t in v),
        )
        for k, v in result.items()
    }


def assessment_summary():
    rows = population()
    readings = team_scores.replay()
    results = []
    for engine in ("lora", "reference"):
        out = defaultdict(list)
        for r in predictions(rows, engine, readings):
            out[r["cohort"], r["y"]].append(r)
        for (cohort, y), items in sorted(out.items()):
            views = {k: assessment(items, k) for k in teams.SHAPES}
            common = [r for r in items if set(r["scores"]) == set(teams.SHAPES)]
            results.append(
                dict(
                    cohort=cohort,
                    engine=engine,
                    y=y,
                    views=views,
                    any_available=multiple(items),
                    complete=multiple(common),
                    matched={k: assessment(common, k) for k in teams.SHAPES},
                )
            )
            print(
                engine,
                cohort,
                y,
                [(k, z["as_model"]["numerator"], z["n"]) for k, z in views.items()],
                flush=True,
            )
    save_json(
        ASSESSMENT, dict(record=sha256(team_scores.META), readings=results, drift=earlier(rows, readings))
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["observed", "assessment"])
    args = parser.parse_args()
    with threadpool_limits(1):
        (observed if args.stage == "observed" else assessment_summary)()
