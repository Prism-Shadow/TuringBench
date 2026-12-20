"""Learn to order given shots using a training-only continuity model.

Edit decision lists and objective transitions are the outputs. No art, video frames, sound,
titles, dialogue or identifying text are distributed with the study.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from .common import RAW, SEED, read, row, summarize, uid, write
from .motion import FPS, describe, features, media, pair_matrix, panels, windows

CACHE = Path("work/shots")
EXTERNAL = ("prelinger", "travel")


def archive_entry(p):
    source = p.relative_to(RAW).as_posix()
    meta = json.loads((Path("origin") / (source + ".json")).read_text(encoding="utf-8"))
    if meta["mtime"] >= 1640995200 or meta["created"] >= "2022" or meta["asof"] >= "2022":
        raise ValueError("post-cutoff material")
    return (source, p, int(meta["asof"][:4]), "ia:" + meta["author_hash"], source.split("/")[0] in EXTERNAL)


def ducks():
    with ZipFile(RAW / "ducks.zip") as z:
        root = z.namelist()[0]
        doc = json.loads(z.read(root + "ducks.storyboarder"))
        images = []
        for item in doc["boards"]:
            if item.get("lastEdited", 0) >= 1640995200000:
                raise ValueError("post-cutoff revision")
            path = root + "images/" + item["url"].replace(".png", "-thumbnail.png")
            images.append(Image.open(BytesIO(z.read(path))))
        desc = panels(images)
        rec = row(
            "storyboard",
            "ducks.zip",
            "ducks",
            "ducks",
            desc,
            year=2017,
            split="external",
            explicit_panels=True,
        )
        write(CACHE / "ducks.jsonl.gz", [rec])
        print("ducks", len(desc), flush=True)


def process(job):
    cv2.setNumThreads(1)
    source, path, year, group, external = job
    board = source.startswith("boards/")
    domain = "storyboard" if board else "finished-video"
    target = CACHE / (uid(source, path.name) + ".jsonl.gz")
    if target.exists():
        return
    frames, db = media(path)
    segments = describe(frames, db, board)
    rec = row(
        domain,
        source,
        path.name,
        group,
        segments,
        year=year,
        split="external" if external else None,
        explicit_panels=False,
        frames=len(frames),
        audio=db is not None,
    )
    write(target, [rec])
    print(source, path.name, len(segments), flush=True)


def extract(name, workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    if name == "boards":
        ducks()
    jobs = [archive_entry(p) for p in sorted((RAW / name).glob("*")) if p.suffix != ".part"]
    with mp.Pool(workers) as pool:
        pool.map(process, jobs, chunksize=1)
    print("inspected", name, len(jobs), flush=True)


def order(scores):
    """Maximum adjacent compatibility with fixed opening and closing. Never consult ground truth."""
    n = len(scores)

    @lru_cache(None)
    def best(start, rest):
        if not rest:
            return float(scores[start, n - 1]), (n - 1,)
        options = []
        for nxt in rest:
            value, suffix = best(nxt, tuple(x for x in rest if x != nxt))
            options.append((float(scores[start, nxt]) + value, (nxt,) + suffix))
        return max(options)

    return (0,) + best(0, tuple(range(1, n - 1)))[1]


def greedy(scores):
    left, out = set(range(1, len(scores) - 1)), [0]
    while left:
        chosen = max(sorted(left), key=lambda j: scores[out[-1], j])
        left.remove(chosen)
        out.append(chosen)
    return tuple(out + [len(scores) - 1])


def fold_id(r):
    return int(r["group"][:8], 16) % 5 if r["split"] == "train" else -1


def train(samples, fold):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y = [], []
    for r, desc, mat in samples:
        if fold_id(r) in (fold, -1):
            continue
        for a in range(len(desc)):
            for b in range(len(desc)):
                if abs(a - b) == 1 and b < a:
                    continue
                if a != b:
                    x.append(mat[a, b])
                    y.append(int(b == a + 1))
    learner = ExtraTreesClassifier(
        n_estimators=140,
        max_depth=9,
        min_samples_leaf=6,
        random_state=SEED + fold,
        class_weight="balanced",
        n_jobs=2,
    )
    alt = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, class_weight="balanced"))
    return learner.fit(x, y), alt.fit(x, y)


def generate(documents, board):
    domain = "storyboard" if board else "finished-video"
    samples = []
    for original in documents:
        if original["domain"] != domain:
            continue
        seq = original["human"]
        for i, desc in enumerate(windows(seq, limit=20)):
            item = {k: v for k, v in original.items() if k != "human"}
            item.update(
                case=uid(original["case"], i),
                locator=f"{original['locator']}/{i}",
                n_shots=len(desc),
                rates=1 if original["explicit_panels"] else FPS,
                cuts=[[s["start"], s["end"]] for s in desc],
            )
            samples.append((item, desc, pair_matrix(desc, board)))
    print(domain, "works", len({r["group"] for r, _, _ in samples}), "sequences", len(samples), flush=True)
    for fold in range(-1, 5):
        todo = [item for item in samples if fold_id(item[0]) == fold]
        if not todo:
            continue
        estimators = train(samples, fold)
        batch = np.concatenate([mat.reshape(-1, mat.shape[-1]) for _, _, mat in todo])
        scores = [m.predict_proba(batch)[:, 1] for m in estimators]
        base = 0
        for rec, desc, mat in todo:
            n = len(desc)
            # Randomise the internal index space before search, including the tie break.
            choice = np.random.default_rng(int(rec["case"][:8], 16))
            permute = np.r_[0, choice.permutation(np.arange(1, n - 1)), n - 1]
            orders = []
            for vec, decode in zip(scores, (order, greedy)):
                view = vec[base : base + n * n].reshape(n, n)
                permuted = view[np.ix_(permute, permute)]
                sequence = decode(np.log(np.clip(permuted, 1e-6, 1)))
                orders.append([int(permute[j]) for j in sequence])
            base += n * n
            one, two = orders
            rec.update(
                human=features(desc, board),
                ai=features([desc[j] for j in one], board),
                alternative=features([desc[j] for j in two], board),
                model="adjacency-forest",
                alt_model="adjacency-logit",
                edl=one,
                alt_edl=two,
                precomputed=True,
            )
            yield rec


def build():
    # Include only entries in the frozen inventory, never stale files left by prior runs.
    from .inventory import INDEX

    paths = [CACHE / "ducks.jsonl.gz"]
    for record in read(INDEX / "files.jsonl.gz"):
        if record["study"] != "editing" or record["name"] == "ducks.zip":
            continue
        source = record["name"]
        if source.split("/")[0] not in ("boards", "films", *EXTERNAL):
            raise ValueError("Unknown film source")
        paths.append(CACHE / (uid(source, Path(source).name) + ".jsonl.gz"))
    originals = [next(read(path)) for path in sorted(paths)]
    for key in ("storyboard", "finished-video"):
        subset = [r for r in originals if r["domain"] == key]
        print(
            key,
            "sources",
            len(subset),
            "groups",
            len({r["group"] for r in subset}),
            "too few shots",
            sum(len(r["human"]) < 6 for r in subset),
            "lengths",
            np.percentile([len(r["human"]) for r in subset], [0, 25, 50, 75, 100]),
        )
    data = list(generate(originals, True)) + list(generate(originals, False))
    summarize(data)
    write("work/editing.jsonl.gz", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["boards", "films", *EXTERNAL, "build"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "build":
        build()
    else:
        extract(args.stage, args.workers)
