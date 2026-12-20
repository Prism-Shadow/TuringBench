"""Read one measured human/model pair locally without exporting the underlying collection."""

from __future__ import annotations

import base64
import io
import json
import math
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from . import pair_index as index
from .catalog import ACTIONS, IMAGES, STUDIES, domain_table, schema, vector
from .common import RAW, uid
from .writing import TEXT_DOMAINS

FOLDERS = {"design": "design", "chart": "charts", "ui": "ui"}


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def binary(data):
    if data.startswith(b"\xff\xd8"):
        kind = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "image/png"
    elif data.startswith(b"fLaC"):
        kind = "audio/flac"
    else:
        raise ValueError("未知媒体编码")
    return f"data:{kind};base64," + encoded(data)


def from_archive(db, row, i):
    import pyarrow.parquet as pq

    r = db.execute("SELECT row_group,item FROM locations WHERE id=? AND side=?", (row["case"], i)).fetchone()
    if not r:
        raise ValueError("媒体位置缺失")
    group, j = r
    field = "ai_source" if i and row["domain"] != "photo-32" else "source"
    path = index.inside(RAW, RAW / row[field])
    if path.suffix != ".parquet":
        raise ValueError("未知媒体文件")
    table = pq.ParquetFile(path)
    name = "audio" if row["domain"] == "speech" else "image"
    batches = table.iter_batches(batch_size=32, columns=[name], row_groups=[group])
    for batch in batches:
        if j < len(batch):
            data = batch.column(0)[j].as_py()
            return data if isinstance(data, bytes) else data["bytes"]
        j -= len(batch)
    raise ValueError("未找到对应原件")


def filmstrip(r):
    """The same middle frames, shot boundaries and sequence used by the measurement."""
    from . import motion

    cuts = r["cuts"]
    if r.get("explicit_panels"):
        from PIL import Image

        with ZipFile(index.inside(RAW, RAW / "ducks.zip")) as z:
            root = z.namelist()[0]
            doc = json.loads(z.read(root + "ducks.storyboarder"))
            images = [
                z.read(root + "images/" + x["url"].replace(".png", "-thumbnail.png")) for x in doc["boards"]
            ]
        descriptions = motion.panels([Image.open(io.BytesIO(b)) for b in images])
        display = [dict(src=binary(images[start])) for start, end in cuts]
    else:
        # The frame-rate-normalized preview is a measurement, not a rendered movie.
        frames, loud = motion.media(index.inside(RAW, RAW / r["source"]))
        if len(frames) != r["frames"] or r["rates"] != motion.FPS:
            raise ValueError("解码帧数或速率发生变化")
        descriptions = motion.describe(frames, loud, r["domain"] == "storyboard")
        display = []
        for start, end in cuts:
            if not 0 <= start < end <= len(frames):
                raise ValueError("镜头位置错误")
            item = dict(
                raw=encoded(frames[(start + end - 1) // 2].tobytes()),
                width=motion.WIDTH,
                height=motion.HEIGHT,
                seconds=round((end - start) / motion.FPS, 2),
            )
            if loud is not None:
                item["db"] = round(float(loud[start:end].mean()), 1)
            display.append(item)
    by_cut = {(s["start"], s["end"]): s for s in descriptions}
    parts = [by_cut[tuple(c)] for c in cuts]
    if sorted(r["edl"]) != list(range(len(cuts))):
        raise ValueError("镜头顺序无效")
    for order in (range(len(parts)), r["edl"]):
        x = motion.features([parts[i] for i in order], r["domain"] == "storyboard")
        yield dict(kind="sequence", frames=[display[i] for i in order]), x


def objects(db, r):
    d = r["domain"]
    if d in STUDIES["editing"]:
        yield from filmstrip(r)
        return
    for i, side in enumerate(index.SIDES):
        value = r[side]
        if d in TEXT_DOMAINS or d == "python":
            if d == "python":
                from .programs import features
            else:
                from .writing import features
            yield dict(kind="code" if d == "python" else "text", body=value), features(value)
        elif d in ACTIONS:
            from .actions import features

            yield dict(kind="events", body=value), features(value, d)
        elif d in IMAGES:
            from .pixels import features

            if d in ("photo", "photo-32"):
                data = from_archive(db, r, i)
            else:
                path = index.inside(Path("work") / FOLDERS[index.BY_DOMAIN[d]], value)
                if path.suffix.lower() != ".png" or path.stat().st_size > 64 * 1024**2:
                    raise ValueError("异常预览文件")
                data = path.read_bytes()
            yield dict(kind="image", src=binary(data)), features(data, d)
        elif d == "speech":
            from .speech import features, load_audio

            data = from_archive(db, r, i)
            yield dict(kind="audio", src=binary(data)), features(load_audio(data))
        else:
            raise ValueError("未知领域")


def predictions(d, row, order):
    if row["split"] != "test":
        return []
    from .__main__ import Recorded, saved_result
    from .decision import saved_script

    reports = []
    cols = schema(d)["columns"]
    for side in order:
        values = Recorded(zip(cols, row["x"][side], strict=True))
        values.script = saved_script(d, row["case"], side)
        report = saved_result((d, values, [], None))
        reports.append({k: report[k] for k in ("probability", "conclusion", "flags", "evidence")})
    return reports


def pair(db, domain, split="test", number=1, case=None, setting=None):
    from . import genre_reader, genres

    if domain in genres.LABELS:
        return genre_reader.pair(domain, split, number, case, setting)
    if setting is not None:
        raise ValueError("该领域没有附加生成设置")
    number, published, local = index.lookup(db, domain, split, number, case)
    s = schema(domain)
    sides = []
    largest = 0.0
    for i, (value, observed) in enumerate(objects(db, local)):
        x = vector(s["columns"], observed)
        for a, b in zip(x, published["x"][i], strict=True):
            if not math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5):
                raise ValueError("实测值与发布记录不一致")
            largest = max(largest, abs(a - b))
        sides.append(value)
    if len(sides) != 2:
        raise ValueError("配对残缺")
    # The screen is a self-test. The key is available in the local response.
    correct = int(uid("material-order", domain, published["case"]), 16) % 2
    order = (correct, 1 - correct)
    stats = [
        [s["description"][k], *[published["x"][j][i] for j in order]] for i, k in enumerate(s["columns"])
    ]
    checks = [
        [s["checks"][k], *[values[j] for j in order]] for k, values in published.get("checks", {}).items()
    ]
    return dict(
        domain=domain,
        number=number,
        case=published["case"],
        split=published["split"],
        year=published["year"],
        source=published["source"],
        model=published["model"],
        language=published["lang"],
        context=local.get("context") if domain in TEXT_DOMAINS else None,
        items=[sides[i] for i in order],
        correct=correct,
        predictions=predictions(domain, published, order),
        checks=checks,
        statistics=stats,
        maximum_difference=largest,
    )


def metadata(db):
    from . import genre_reader
    from .classify import DEFAULT_NOTE, NOTES
    from .study_scope import read_scope

    totals = index.counts(db)
    scope = read_scope()
    data = []
    for d, v in domain_table().items():
        desc = scope.get(d, {})
        data.append(
            dict(
                id=d,
                **v,
                counts=totals[d],
                description=desc.get("measured", ""),
                warning=desc.get("limit", NOTES.get(d, DEFAULT_NOTE)),
            )
        )
    return dict(domains=data + genre_reader.metadata(), splits=index.SPLITS)


def verify(db, all_splits=False):
    """A separate I/O smoke test. It never displays or dumps source content."""
    maximum = 0
    n = 0
    for item in metadata(db)["domains"]:
        d, stats = item["id"], item["counts"]
        keys = [k for k in index.SPLITS if stats.get(k)]
        for key in keys if all_splits else islice(keys, 1):
            r = pair(db, d, key)
            maximum = max(maximum, r["maximum_difference"])
            n += 1
        print(d, r["items"][0]["kind"], n, "checked", flush=True)
    print("Maximum absolute difference", maximum, flush=True)
