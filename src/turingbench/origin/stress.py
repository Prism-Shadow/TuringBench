"""Supplementary real-world checks. No fitting or threshold selection on these records."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

from .common import RAW, uid, write
from .writing import features as written


def decks():
    import cv2
    import numpy as np
    import pymupdf

    from .pictures import Near
    from .pixels import features, signature

    cv2.setNumThreads(1)
    near = Near()
    seen = set()
    report = Counter()
    for source in ("slides.zip", "slide-pbi.zip"):
        with ZipFile(RAW / source) as z:
            for name in sorted(z.namelist()):
                if not name.lower().endswith(".pdf") or (
                    source == "slides.zip" and not name.endswith(".slides.pdf")
                ):
                    continue
                data = z.read(name)
                doc = hashlib.sha256(data).hexdigest()
                if doc in seen:
                    report["repeat_deck"] += 1
                    continue
                seen.add(doc)
                with pymupdf.open(stream=data, filetype="pdf") as pdf:
                    report[source, "decks"] += 1
                    for page in pdf:
                        rect = page.rect
                        aspect = rect.width / max(rect.height, 0.01)
                        if not 1.18 <= aspect <= 2.2:
                            report["not_landscape"] += 1
                            continue
                        zoom = 960 / rect.width
                        pix = page.get_pixmap(
                            matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False
                        )
                        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                        if image.std() < 3 or near.present(*signature(image)):
                            report[source, "blank_or_repeat"] += 1
                            continue
                        report[source, "pages"] += 1
                        yield dict(
                            case=uid("slide-stress", doc, page.number),
                            group=uid("deck", doc),
                            model="historical",
                            y=0,
                            source=source,
                            x=features(image, "slide-aesthetics"),
                        )
    print(report, flush=True)


def essays(domain):
    # Labels here only describe the auxiliary corpus. The date is not independently audited.
    rows = json.loads((RAW / "bias.json").read_text(encoding="utf-8"))
    for i, r in enumerate(rows):
        target = "abstract" if r["domain"].startswith("CS224N") else "personal-essay"
        if target != domain:
            continue
        key = uid("bias", i)
        yield dict(
            case=key,
            group=key,
            y=int(r["kind"] == "AI-Generated"),
            source="bias.json",
            model=r["domain"],
            x=written(r["text"]),
        )


def two_humans():
    """Leader rows record both participants. The other perspective lacks joint inputs."""
    import ast
    import csv
    from collections import defaultdict

    from .actions import features
    from .games import player_view

    games = defaultdict(list)
    with (RAW / "cook_hh.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["completed"] != "True" or r["is_leader"] != "True" or not r["joint_action"]:
                continue
            session = (r["run"], r["workerid_num"], r["round_num"], r["layout_name"])
            games[session].append(
                (int(float(r["cur_gameloop"])), *(r[k] for k in ("joint_action", "state", "next_state")))
            )
    seen = set()
    for session, seq in games.items():
        seq = sorted(seq)[:400]
        if len(seq) < 100 or len({v[0] for v in seq}) != len(seq) or uid(seq) in seen:
            continue
        seen.add(uid(seq))
        data = {
            k: [ast.literal_eval(v[i]) for v in seq]
            for i, k in enumerate(("joint_action", "state", "next_state"), 1)
        }
        for player in (0, 1):
            raw = player_view(data, range(len(seq)), player)
            yield dict(
                case=uid("hh", session, player),
                group=uid("leader", *session[:2]),
                model="human-human",
                y=0,
                source="cook_hh.csv",
                x=features(raw, "game-cooperation"),
            )


if __name__ == "__main__":
    write("work/game-cooperation-stress.jsonl.gz", two_humans())
    for d in ("personal-essay", "abstract"):
        write(f"work/{d}-stress.jsonl.gz", essays(d))
    write("work/slide-aesthetics-stress.jsonl.gz", decks())
