"""Matched comparisons with one independent human vote at a time, clustered by distinct question."""

from __future__ import annotations

import numpy as np

from . import indirect as src
from . import rotations
from .catalog import save_json, sha256
from .common import SEED, read

YES = src.NAMES.index("yes")
NO = src.NAMES.index("no")
IF = src.NAMES.index("conditional")
TASKS = ("agreement", "no_as_yes", "conditional_as_yes")
BOOT = 4000


def heldout(votes):
    """A 5 x 5 matrix of reference-by-held-out-vote counts; at most five usable votes per example."""
    votes = np.asarray(votes)
    if (
        votes.shape != (len(src.NAMES),)
        or votes.dtype.kind not in "iu"
        or votes.sum() != 5
        or np.any(votes < 0)
    ):
        raise ValueError("Expected a five-vote example")
    matrix = np.zeros((len(votes), len(votes)), dtype=int)
    for held, count in enumerate(votes):
        if count:
            rest = votes.copy()
            rest[held] -= 1
            if rest.max() >= 3:
                matrix[rest.argmax(), held] += count
    return matrix


def measures(cells):
    return np.stack((cells.trace(axis1=1, axis2=2), cells[:, NO, YES], cells[:, IF, YES]), axis=-1)


def summarize(votes, cells):
    denom = cells.sum(axis=2)
    total = denom.sum(axis=1)
    denominator = np.stack((total, denom[:, NO], denom[:, IF]), axis=-1)
    human = measures(cells)
    stats = dict(
        questions=len(votes),
        units=int(total.sum()),
        with_reference=int((total > 0).sum()),
        unanimous=int((votes.max(axis=1) == 5).sum()),
        votes=votes.sum(axis=0).tolist(),
        denominators=denominator.sum(axis=0).tolist(),
        unique=(denominator > 0).sum(axis=0).tolist(),
        pairs_agree=float((votes * (votes - 1)).sum() / (len(votes) * 20)),
        random_reader_matrix=(votes.T @ votes - np.diag(votes.sum(axis=0))).tolist(),
        reader_matrix=cells.sum(axis=0).tolist(),
        reader_hits=human.sum(axis=0).tolist(),
    )
    return stats, human, denominator


def current(votes, cells, choice):
    if len(choice) != len(cells) or np.any(choice < 0) or np.any(choice >= len(src.NAMES)):
        raise ValueError("Unknown decision")
    pred = np.eye(len(src.NAMES), dtype=int)[choice]
    matrix = cells.sum(axis=2)[:, :, None] * pred[:, None, :]
    hits = measures(matrix)
    stats = dict(
        counts=pred.sum(axis=0).tolist(),
        matrix=matrix.sum(axis=0).tolist(),
        hits=hits.sum(axis=0).tolist(),
        random_reader_matrix=(votes.T @ pred).tolist(),
        pairs_agree=float((votes * pred).sum() / (len(votes) * 5)),
    )
    return stats, hits


def intervals(deltas, den, draws=BOOT):
    """One vector of nonparametric bootstrap weights across all three endpoints and all readers."""
    n = len(den)
    if n < 2 or np.any(den.sum(axis=0) <= 0):
        raise ValueError("No reference group")
    mu = deltas.sum(axis=0) / den.sum(axis=0)
    simulated = []
    generator = np.random.default_rng(SEED)
    for i in range(0, draws, 64):
        ix = generator.integers(n, size=(min(64, draws - i), n))
        weights = np.stack([np.bincount(row, minlength=n) for row in ix]).astype(float)
        denominators = weights @ den
        keep = (denominators > 0).all(axis=1)
        numer = (weights @ deltas.reshape(n, -1)).reshape(-1, *mu.shape)
        simulated.append(numer[keep] / denominators[keep, None, :])
    boot = np.concatenate(simulated)
    if len(boot) < 0.99 * draws:
        raise ValueError("Too many empty replicates")
    sd = boot.std(axis=0, ddof=1)
    dev = np.divide(np.abs(boot - mu), sd, out=np.zeros_like(boot), where=sd > 1e-14)
    quant = float(np.quantile(dev.max(axis=(1, 2)), 0.95, method="higher"))
    return dict(
        attempted=draws,
        usable=len(boot),
        critical=quant,
        contrasts={
            model: {
                key: dict(
                    diff=float(mu[m, t]),
                    se=float(sd[m, t]),
                    simultaneous=[
                        float(max(-1, mu[m, t] - quant * sd[m, t])),
                        float(min(1, mu[m, t] + quant * sd[m, t])),
                    ],
                )
                for t, key in enumerate(TASKS)
            }
            for m, model in enumerate(src.MODELS)
        },
    )


def selections(name, items):
    checks = []
    for item, row in zip(items, read(src.public(name)), strict=True):
        src.check(row, name, item, src.GOAL)
        checks.append(rotations.consensus(row["scores"], src.shuffled(item)))
    primary = np.array([x["choice"] for x in checks])
    forward = np.array([x["clockwise"] for x in checks])
    reverse = np.array([x["reversed"] for x in checks])
    stable = np.array([max(x["design_wins"]) == 2 * len(src.NAMES) for x in checks])
    diagnostics = dict(
        file=sha256(src.public(name)),
        mean_legal_mass=float(np.mean([x["legal_mass"] for x in checks])),
        direction_changed=int((forward != reverse).sum()),
        stable=int(stable.sum()),
        ties=int(sum(x["margin"] == 0 for x in checks)),
        letter_wins=np.sum([x["letter_wins"] for x in checks], axis=0).tolist(),
    )
    return primary, forward, reverse, diagnostics


def run():
    trials = list(src.trials())
    scenes = np.array([r["scene"] for r in trials])
    votes = np.array([r["votes"] for r in trials])
    cells = np.stack([heldout(v) for v in votes])
    stats, human, den = summarize(votes, cells)
    stats["always_yes"] = current(votes, cells, np.full(len(cells), YES))[0]
    by_scene = {scene: summarize(votes[scenes == scene], cells[scenes == scene])[0] for scene in src.CONTEXTS}
    errors = []
    models = {}
    for name in src.MODELS:
        choice, fwd, rev, diagnostics = selections(name, trials)
        model, hits = current(votes, cells, choice)
        for key, ids in [("forward", fwd), ("reverse", rev)]:
            diagnostics[key] = current(votes, cells, ids)[0]
        model["checks"] = diagnostics
        models[name] = model
        errors.append(hits - human)
        for scene, results in by_scene.items():
            mask = scenes == scene
            results[name] = current(votes[mask], cells[mask], choice[mask])[0]
    inference = intervals(np.stack(errors, axis=1), den)
    result = dict(
        sample=sha256(src.INDEX),
        columns=src.NAMES,
        endpoints=TASKS,
        aggregate=stats,
        scenes=by_scene,
        models=models,
        inference=inference,
    )
    save_json(src.SUMMARY, result)
    print(stats, flush=True)
    print(inference, flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        run()
