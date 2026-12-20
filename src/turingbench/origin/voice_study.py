"""Held-out diagnostic on waveform-matched archival speech, clustered by reader."""

from __future__ import annotations

import argparse
from collections import defaultdict
from statistics import median

from . import review_metrics, transfer
from . import voice_archive as arc
from . import voice_inputs as corpus
from .catalog import RESULTS, load_json, save_json
from .classify import artifacts
from .common import uid
from .decision import decide, sample_flags
from .evidence import calibrated
from .metrics import paired

STUDIES = {f"voice-{v}": "speech" for v in corpus.HISTORIES}
FIELDS = ("energy_jump", "silent", "periodic_sd", "flux")
DEST = RESULTS / "voice.json"


def entries(archive, name):
    view = name.removeprefix("voice-")
    for row in archive:
        for system in arc.SYSTEMS:
            yield dict(
                uid=uid("voice", view, row["case"], system),
                case=row["case"],
                group=row["group"],
                system=system,
                x=row["x"][view][system],
            )


def items(name, raw=False):
    if raw or name not in STUDIES:
        raise ValueError("Only anonymous measurements can be scored")
    yield from entries(corpus.rows(), name)


def drift(archive, draws):
    """Use the band-limited original as the aligned reference condition."""
    measures = {}
    groups = [r["group"] for r in archive]
    for system in arc.MODELS:
        condition = {}
        for i, k in enumerate(corpus.COLUMNS):
            human = [v["drift"][corpus.CONTROL][i] for v in archive]
            val = [v["drift"][system][i] for v in archive]
            if k == "lag_frames":
                human = list(map(abs, human))
                val = list(map(abs, val))
                k = "absolute_" + k
            condition[k] = dict(
                **paired(groups, human, val, "voice-variations", draws, False),
                median_human=median(human),
                median_ai=median(val),
            )
        measures[system] = condition
    return measures


def acoustic(archive, draws):
    columns = corpus.columns()
    groups = [r["group"] for r in archive]
    out = []
    for view in corpus.HISTORIES:
        for k in FIELDS:
            ix = columns.index(k)
            human = [r["x"][view]["gt"][ix] for r in archive]
            for system in arc.MODELS:
                ai = [r["x"][view][system][ix] for r in archive]
                out.append(
                    dict(
                        history=view,
                        measure=k,
                        model=system,
                        **paired(groups, human, ai, "voice-acoustic", draws, False),
                    )
                )
    return out


def calibrated_records(inputs, margins, engine):
    schema, ref, settings, _ = artifacts("speech")
    cal = settings[engine]
    observed = {}
    for r, z in zip(inputs, margins, strict=True):
        flags = sample_flags(r["x"], schema, ref)
        p = calibrated(z, cal)
        verdict, why = decide(cal, p, p, flags)
        key = r["case"], r["system"]
        if key in observed:
            raise ValueError("Duplicate audio rating")
        observed[key] = (p, verdict, "outlier" in why)
    return cal["high"], observed


def score(archive, engine, draws):
    scored = []
    flags = defaultdict(list)
    groups = [r["group"] for r in archive for _ in range(2)]
    y = [0, 1] * len(archive)
    for name in STUDIES:
        batch = list(entries(archive, name))
        margins = transfer.predictions(name, engine, "speech", batch)
        high, lookup = calibrated_records(batch, margins, engine)
        for system in arc.MODELS:
            paired_obs = [lookup[r["case"], s] for r in archive for s in ("gt", system)]
            p, verdict, ood = zip(*paired_obs, strict=True)
            result, _ = review_metrics.assess(y, p, groups, high, verdict, draws)
            scored.append(
                dict(
                    **result,
                    engine=engine,
                    model=system,
                    history=name.removeprefix("voice-"),
                    atypical_human=sum(ood[::2]),
                    atypical_model=sum(ood[1::2]),
                )
            )
            flags[system].append(verdict)
    multiple = [
        dict(engine=engine, model=k, **review_metrics.multiple(y, groups, vs, draws)[0])
        for k, vs in flags.items()
    ]
    return scored, multiple


def summary(draws=1000):
    archive = list(corpus.rows())
    if not archive:
        raise ValueError("Missing subjects")
    scored = []
    multiple = []
    for engine in ("reference", "lora"):
        ratings, sensitivity = score(archive, engine, draws)
        scored.extend(ratings)
        multiple.extend(sensitivity)
    data = dict(
        inputs=load_json(corpus.INDEX),
        draws=draws,
        scores=scored,
        history_sensitivity=multiple,
        acoustic=acoustic(archive, draws),
        alignment=drift(archive, draws),
    )
    save_json(DEST, data)
    print(len(archive), len(scored), "comparisons", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--base")
    a = p.parse_args()
    if a.step == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, STUDIES, items)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
