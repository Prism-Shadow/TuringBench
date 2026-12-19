"""Optional, local reader for the six supplemental text panels. Keep only record offsets in memory."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import genres as g
from . import genres_build as build
from . import pair_index as index
from .catalog import load_json, sha256
from .common import uid

REPEAT = g.COLS.index("word_repeat4")


def available():
    return all(build.record(d).is_file() and build.index(d).is_file() for d in g.LABELS)


def metadata():
    if not available():
        return []
    return [
        dict(
            id=d,
            label=label,
            family="genres",
            counts=load_json(g.index(d))["paired"],
            description=f" · 同题的英文{'末尾' if d == 'recipes' else '开头'} 80 个字词，揭晓后可以切换生成设置。",
            warning="一题有多个模型版本。题名相同不能保证具有同样的资料或写作意图。",
        )
        for d, label in g.LABELS.items()
    ]


def caption(j):
    m, mode, penalty = g.CONFIGS[j]
    return " · ".join(
        (m, "随机采样" if mode == "sampling" else "贪心", "加重复惩罚" if penalty == "yes" else "无额外惩罚")
    )


@lru_cache(maxsize=6)
def offsets(workspace, d):
    g.field(d)
    local = index.inside(workspace, build.record(d))
    manifest = index.inside(workspace, build.index(d))
    if sha256(local) != load_json(manifest)["data"]:
        raise ValueError("Private comparison archive changed")
    info = load_json(g.index(d))
    if sha256(g.archive(d)) != info["data"] or info["configurations"] != [list(x) for x in g.CONFIGS]:
        raise ValueError("Different public panel")
    private = {r["case"]: (pos, h) for r, pos, h in index.lines(local)}
    by_id = {}
    by_position = {}
    n = Counter()
    for r, pos, h in index.lines(g.archive(d)):
        if r["primary"] is None:
            continue
        case = r["case"]
        s = r["split"]
        if case in by_id or case not in private or s not in index.SPLITS:
            raise ValueError("Missing private or duplicate published sample")
        n[s] += 1
        by_id[case] = (s, n[s], private.pop(case), (pos, h))
        by_position[(s, n[s])] = case
    if n != info["paired"]:
        raise ValueError("Inconsistent genre sizes")
    return by_id, by_position


def checked(public, local, j):
    if (
        type(j) is not int
        or j < 0
        or j >= len(g.CONFIGS)
        or not public["ai"][j]
        or not local["ai"][j]
        or any(public[k] != local[k] for k in ("case", "group", "year", "archives", "split"))
    ):
        raise ValueError("Different or unavailable generation")
    bodies = [local["human"], local["ai"][j]]
    features = [public["human"], public["ai"][j]]
    maximum = 0.0
    for text, expected in zip(bodies, features, strict=True):
        for a, b in zip(g.features(text), expected, strict=True):
            if not math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5):
                raise ValueError("Local text differs from published measurements")
            maximum = max(maximum, abs(a - b))
    return bodies, features, maximum


def predictions(d, published, j, values, order):
    from . import counts, counts_app

    if published["split"] != "test" or not counts.SUMMARY.exists():
        return []
    records = []
    for side in order:
        tag = side if side == 0 or j == published["primary"] else f"v{j:02d}"
        observation = (d, dict(zip(g.COLS, values[side], strict=True)), [], None)
        result = counts_app.review(observation, 0.5, record=(published["case"], tag))
        records.append(
            dict(
                probability=result["probability"],
                conclusion=result["conclusion"],
                flags=result["flags"],
                lines=counts_app.highlights(result),
                audit=result["audit"]["note"],
            )
        )
    return records


def pair(d, split, number, case, setting):
    if d not in g.LABELS or split not in index.SPLITS or type(number) is not int or number < 1:
        raise ValueError("Unsupported panel")
    workspace = Path("work").resolve(strict=True)
    by_id, by_position = offsets(workspace, d)
    if case is None:
        case = by_position.get((split, number))
    if not isinstance(case, str) or case not in by_id:
        raise ValueError("Missing comparison")
    split, number, private, public = by_id[case]
    local = index.at(index.inside(workspace, build.record(d)), *private)
    row = index.at(g.archive(d), *public)
    if row["case"] != case or row["split"] != split or row["primary"] != build.primary(case, row["ai"]):
        raise ValueError("Wrong example")
    j = row["primary"] if setting is None else setting
    bodies, values, maximum = checked(row, local, j)
    correct = int(uid("supplement-order", d, case, j), 16) % 2
    order = (correct, 1 - correct)
    stats = [[g.writing.TEXT_NAMES[k], *[values[side][i] for side in order]] for i, k in enumerate(g.COLS)]
    alternatives = [
        dict(index=n, label=caption(n), repeat=v[REPEAT], primary=n == row["primary"])
        for n, v in enumerate(row["ai"])
        if v
    ]
    return dict(
        domain=d,
        number=number,
        case=case,
        split=split,
        year=row["year"],
        source="RAID · " + g.field(d),
        language="en",
        model=caption(j),
        context=None,
        items=[dict(kind="text", body=bodies[k]) for k in order],
        correct=correct,
        predictions=predictions(d, row, j, values, order),
        checks=[],
        statistics=stats,
        maximum_difference=maximum,
        alternatives=alternatives,
        setting=j,
        repeat=row["human"][REPEAT],
        primary=row["primary"],
    )
