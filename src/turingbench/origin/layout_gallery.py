"""Publish schematic, content-free comparisons of the conference layout tasks."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from . import conference as corpus
from . import conference_design as design
from . import page_detail as detail
from .common import uid

SYSTEMS = ("original", "snapped", "greedy", "qvl", "ministral")
# Omit the 32 random trials. Show both presentation orders of each model.
INDICES = (0, 1, 34, 35, 36, 37, 38)


def scale(values):
    return np.rint(np.asarray(values) * 1_000_000).astype(int).tolist()


def example(r, coords, counts):
    pick = int(uid("layout-generator-order", r["case"]), 16) % 4 + 3
    side = int(uid("layout-left-right", r["case"]), 16) % 2
    if not re.fullmatch(r"[A-Za-z0-9.-]+", r["article"]):
        raise ValueError("Unexpected conference publication ID")
    if not min(counts["moved"]):
        raise ValueError("This sample is missing measurements")
    views = coords[list(INDICES)]
    stats = detail.geometry(r, views)
    settings = []
    for j, i in enumerate(INDICES):
        settings.append(
            dict(
                xy=scale(coords[i]),
                hits=counts["conflicts"][i],
                clear=int(round(stats["separated"][j] * detail.N)),
                space=int(round(stats["open_space"][j] * 10201)),
                first=bool(stats["large_first"][j]) if "large_first" in stats else None,
            )
        )
    identical = settings[pick]["xy"] == settings[1]["xy"]
    layout = dict(
        fixed=scale(r["fixed"]),
        pictures=scale(r["figures"]),
        font=scale(r["font"]),
        blocks=scale(np.asarray(r["moving"])[:, 2:]),
        article=r["article"],
        page=r["page"],
        aspect=r["aspect"],
        total=sum(counts["moved"]),
        duplicate=detail.duplicated(r),
        pick=pick,
        settings=settings,
    )
    return dict(
        case=r["case"],
        domain=r["domain"],
        year=r["year"],
        layout=layout,
        modelSide=side,
        identical=identical,
        items=[pick, 1] if not side else [1, pick],
    )


def extend(book):
    if detail.ORDER != ("original", "snapped", "uniform", *SYSTEMS[2:]) or detail.SIZES != (
        1,
        1,
        32,
        1,
        2,
        2,
    ):
        raise ValueError("Different order of spatial trials")
    from . import layout_score
    from .catalog import load_json

    params = load_json(layout_score.FILE)
    counts = detail.items()
    for d in design.DOMAINS:
        decoded = detail.readers(d)
        for r in corpus.records(d):
            coords = detail.placements(r, decoded)
            item = example(r, coords, counts.pop(r["case"]))
            if params["membership"][r["author"]] == "test":
                model = params["domains"][d]["full"]
                vals = layout_score.measures(r, coords[list(INDICES[1:])])
                for metric, record in zip(vals, item["layout"]["settings"][1:], strict=True):
                    single = layout_score.evaluate_one(model, metric)
                    record["placement"] = [round(single["probability"], 8), single["alert"]]
                item["layout"]["settings"][0]["placement"] = item["layout"]["settings"][1]["placement"]
            book["rows"].append(item)
    rows = book["rows"]
    if counts or len(set(r["case"] for r in rows)) != len(rows):
        raise ValueError("Inconsistent comparison count")
    rows.sort(key=lambda r: uid("readable-sequence", r["case"]))
    book["counts"] = dict(Counter(r["domain"] for r in rows))
    return book
