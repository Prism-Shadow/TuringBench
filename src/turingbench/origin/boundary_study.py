"""Reader suspicion at the first generated sentence, conditional on still reading the passage."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import NormalDist, fmean

import numpy as np
from threadpoolctl import threadpool_limits

from . import boundary as b
from .catalog import load_json, save_json, sha256
from .consistency import holm

OUTCOMES = ("stop", *b.REASONS, "literal4")
STRATA = len(b.GENRES) * 2 * 9
QUANT = NormalDist().inv_cdf(0.975)


def exposures(r, p, mask):
    """One encounter per reached position up to and including the change. Late votes do not become controls."""
    for j in range(min(p, r["last"], 8) + 1):
        stop = int(j == p)
        yield (
            j,
            j == r["last"],
            (stop, *(stop * int(bool(mask & (1 << i))) for i in range(len(b.REASONS))), r["repeat"][j]),
        )


def variance(index, contribution):
    levels, groups = np.unique(index, return_inverse=True)
    g = len(levels)
    if g < 2:
        raise ValueError("Too few clusters")
    sums = np.zeros((g, contribution.shape[1]))
    np.add.at(sums, groups, contribution)
    if np.max(np.abs(sums.sum(axis=0))) > 1e-10:
        raise ValueError("Influences should sum to zero")
    return dict(groups=g, variance=((sums * sums).sum(axis=0) * g / (g - 1)).tolist())


class Risks:
    def __init__(self, records, readers=None, *, details=None):
        self.private = readers is not None
        subjects = {}
        openings = {}
        observations = []
        additions = []
        for r in records:
            genre = b.GENRES.index(r["genre"])
            orig = openings.setdefault(r["group"], len(openings))
            role = b.role(r["model"])
            if self.private:
                votes = readers[r["case"]]
                if Counter(votes.values()) != {(arm, p, mask): n for arm, p, mask, n in r["answers"]}:
                    raise ValueError("Individual answers disagree with released tallies")
                entries = [
                    (arm, p, m, 1, subjects.setdefault(judge, len(subjects)))
                    for judge, (arm, p, m) in votes.items()
                ]
            else:
                entries = [(*q, -1) for q in r["answers"]]
            for arm, p, m, n, subject in entries:
                stratum = 18 * genre + 9 * int(arm == "B")
                for j, switch, y in exposures(r, p, m):
                    if details is not None:
                        additions.append(details[r["case"]][j])
                    observations.append(
                        (
                            orig,
                            subject,
                            stratum + j,
                            int(switch),
                            int(role == "all-human"),
                            int(role == "splice"),
                            n,
                            *y,
                        )
                    )
        self.x = np.asarray(observations, np.int64)
        self.details = np.asarray(additions, np.int64) if details is not None else None
        self.nsubjects = len(subjects)
        if self.x.ndim != 2 or self.x.shape[1] != 7 + len(OUTCOMES):
            raise ValueError("Malformed reader measurements")

    def contrast(self, *, genre=None, arm=None, pure=False, splice=False, minimum=10, components=False):
        """Compare machine onset against the standardized human prefix hazard. Report the covered support."""
        table = self.x
        group = table[:, 2]
        target = table[:, 3].astype(bool)
        human = table[:, 4].astype(bool)
        artificial_break = table[:, 5].astype(bool)
        keep = (
            ~artificial_break if not splice else (artificial_break & target) | (~artificial_break & ~target)
        )
        if pure:
            keep &= target | human
        if genre is not None:
            keep &= group // 18 == b.GENRES.index(genre)
        if arm is not None:
            keep &= (group % 18) // 9 == int(arm == "B")
        return self.estimate(table[keep], STRATA, OUTCOMES, minimum, components)

    def estimate(self, a, n_strata, names, minimum, components, eligible=None):
        sums = np.zeros((n_strata, 2, len(names) + 1), dtype=np.int64)
        np.add.at(sums, (a[:, 2], a[:, 3]), np.column_stack((a[:, 6], a[:, 7:] * a[:, 6, None])))
        valid = sums[:, :, 0].min(axis=1) >= minimum
        if not valid.any():
            raise ValueError("No compatible reader strata")
        xx = a[valid[a[:, 2]]]
        g, z = xx[:, 2], xx[:, 3]
        n0, n1 = sums[:, :, 0].T
        total = n1[valid].sum()
        control = np.zeros((len(valid), len(names)))
        control[valid] = sums[valid, 0, 1:] / n0[valid, None]
        matched = (control * n1[:, None]).sum(axis=0) / total
        actual = sums[valid, 1, 1:].sum(axis=0) / total
        difference = actual - matched
        residual = xx[:, 7:] - control[g]
        influence = np.where(z[:, None] == 1, residual - difference, -residual * (n1[g] / n0[g])[:, None])
        influence = xx[:, 6, None] * influence / total
        opening = variance(xx[:, 0], influence)
        shared = dict(
            strata=int(valid.sum()),
            eligible=int(n1.sum()) if eligible is None else int(eligible),
            first=int(total),
            control=int(n0[valid].sum()),
            groups=opening["groups"],
        )
        if components:
            if not self.private:
                raise ValueError("No individual answers for crossed-reader error bars")
            joint = xx[:, 0] * self.nsubjects + xx[:, 1]
            return dict(
                **shared,
                opening=opening,
                estimate=difference.tolist(),
                reader=variance(xx[:, 1], influence),
                cross=variance(joint, influence),
            )
        outcomes = {}
        for k, name in enumerate(names):
            outcomes[name] = dict(
                first=float(actual[k]),
                matched_human=float(matched[k]),
                difference=float(difference[k]),
                first_events=int(sums[valid, 1, k + 1].sum()),
                control_events=int(sums[valid, 0, k + 1].sum()),
                opening_variance=float(opening["variance"][k]),
            )
        return dict(**shared, measures=outcomes)


def analyses():
    return {
        "primary": {},
        "pure_human": dict(pure=True),
        "splice": dict(splice=True, minimum=1),
        **{g: dict(genre=g) for g in b.GENRES},
        **{k: dict(arm=k) for k in ("A", "B")},
    }


def private_components(records, readers):
    risk = Risks(records, readers)
    return {
        k: risk.contrast(**options, components=True) for k, options in analyses().items() if k != "splice"
    }


def with_variance(public, private, *, adjust=False, names=OUTCOMES):
    for k in ("strata", "eligible", "first", "control", "groups"):
        if public[k] != private[k]:
            raise ValueError("Different population")
    p = []
    for j, name in enumerate(names):
        row = public["measures"][name]
        if (
            abs(row["difference"] - private["estimate"][j]) > 1e-12
            or abs(row["opening_variance"] - private["opening"]["variance"][j]) > 1e-12
        ):
            raise ValueError("Reader clusters disagree with public strata")
        reader_var, interaction = (private[k]["variance"][j] for k in ("reader", "cross"))
        if not all(0 <= v < math.inf for v in (reader_var, interaction)):
            raise ValueError("Invalid variance components")
        pooled = row["opening_variance"] + reader_var
        se = math.sqrt(pooled)
        d = row["difference"]
        row.update(
            se=se,
            reader_variance=reader_var,
            overlap_variance=interaction,
            subtracted_se=math.sqrt(pooled - interaction) if pooled >= interaction else None,
            interval=[d - QUANT * se, d + QUANT * se],
        )
        if adjust:
            # Leave a constant endpoint untested in this family.
            row["p"] = math.erfc(abs(d / se) / math.sqrt(2)) if se else 1.0
            p.append(row["p"])
    if adjust:
        for name, value in zip(names, holm(p), strict=True):
            public["measures"][name]["holm"] = value
    public["readers"] = private["reader"]["groups"]
    public["intersections"] = private["cross"]["groups"]
    return public


def observed(records):
    counts = Counter()
    reasons = defaultdict(Counter)
    rate = defaultdict(list)
    labels = ("early", "on", "late", "none") if records[0]["model"] != "human" else ("false", "clear")
    for r in records:
        votes = Counter()
        for _, p, mask, n in r["answers"]:
            label = b.marks(r["model"], r["last"], p)
            votes[label] += n
            if p == 9:
                continue
            q = reasons[label]
            q["stops"] += n
            q["with_reason"] += n * int(bool(mask))
            for k, key in enumerate([*b.REASONS, "other"]):
                q[key] += n * int(bool(mask & (1 << k)))
            q["literal4"] += n * r["repeat"][p]
            q["reported_and_literal"] += n * r["repeat"][p] * int(bool(mask & b.REPEAT))
        counts.update(votes)
        if set(votes) - set(labels):
            raise ValueError("Mixed source categories in raw rates")
        for key in labels:
            rate[key].append(votes[key] / sum(votes.values()))
    return dict(
        displays=len(records),
        prompts=len({r["group"] for r in records}),
        judgments=sum(counts.values()),
        counts=dict(counts),
        per_display={k: fmean(v) for k, v in rate.items()},
        stops={k: dict(v) for k, v in reasons.items()},
    )


def summary():
    records = list(b.checked())
    aux = load_json(b.VARIANCE)
    if aux["index"] != sha256(b.INDEX):
        raise ValueError("Different RoFT selection")
    risks = Risks(records)
    measured = {}
    for name, options in analyses().items():
        result = risks.contrast(**options)
        if name != "splice":
            with_variance(result, aux["components"][name], adjust=name == "primary")
        measured[name] = result
    sections = defaultdict(list)
    for r in records:
        origin = b.role(r["model"])
        for key in (origin, origin + "/" + r["genre"], origin + "/" + r["genre"] + "/" + r["model"]):
            sections[key].append(r)
    save_json(
        b.SUMMARY,
        dict(
            sample=sha256(b.INDEX),
            variance=sha256(b.VARIANCE),
            hazards=measured,
            raw={k: observed(v) for k, v in sorted(sections.items())},
        ),
    )
    print("novel transitions", measured["primary"]["first"], measured["primary"]["measures"]["stop"])


if __name__ == "__main__":
    with threadpool_limits(1):
        summary()
