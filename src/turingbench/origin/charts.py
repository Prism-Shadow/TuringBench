"""Chart design, holding observations and encoded fields fixed.

Rebuild a static, limited subset of declarative charts. Never run repository code, expressions,
scripts, or URL loads. Data must be inline or present in the pinned local archive.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from io import StringIO
from math import isfinite
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from .common import RAW, dump, read, row, summarize, uid, write

WORK = Path("work/charts")
CASES = Path("work/chart-cases.jsonl.gz")
MARKS = ("bar", "line", "circle", "point", "area", "rect", "square")
SCALE = ("quantitative", "nominal", "ordinal", "temporal")
AGG = ("sum", "mean", "average", "median", "min", "max", "count", "distinct", "stdev")
HEX = re.compile(r"^#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?$")
NUMBER = re.compile(r"^-?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?\d+)?$")


def number(value):
    if isinstance(value, str):
        v = value.strip()
        if len(v) < 40 and NUMBER.fullmatch(v):
            f = float(v)
            if not isfinite(f):
                raise ValueError("infinite")
            return int(f) if f.is_integer() and abs(f) < 1e15 else f
    return value


def in_archive(z, data):
    if isinstance(data.get("values"), list):
        return data["values"]
    url = data.get("url", "")
    target = unquote(urlsplit(url).path).casefold()
    fname = target.rsplit("/", 1)[-1]
    if not fname.endswith((".csv", ".tsv", ".json")):
        return []
    finds = [info for info in z.infolist() if info.filename.casefold().endswith("/" + fname)]
    if len(finds) > 1:
        finds = [i for i in finds if target.endswith("/" + i.filename.split("/", 1)[1].casefold())]
    if len(finds) != 1 or finds[0].file_size > 4_000_000:
        return []
    txt = z.read(finds[0]).decode("utf-8-sig")
    if fname.endswith(".json"):
        return json.loads(txt)
    return list(csv.DictReader(StringIO(txt), delimiter="\t" if fname.endswith(".tsv") else ","))


def axis(item, values, default):
    k = item.get("field")
    t = item.get("type")
    agg = item.get("aggregate")
    if agg is not None and agg not in AGG:
        raise ValueError("aggregate")
    if agg == "count":
        return {"aggregate": "count", "type": "quantitative"}
    if not k or not isinstance(k, str) or len(k) > 120 or any(c in k for c in "[]\\"):
        raise ValueError("field")
    valid = [number(p.get(k)) for p in values if p.get(k) not in [None, ""]]
    if len(valid) < 2 or not all(isinstance(v, (str, int, float)) for v in valid):
        raise ValueError("no observations")
    if t not in SCALE:
        t = "temporal" if item.get("timeUnit") else default
    if t == "quantitative" and sum(isinstance(x, (int, float)) for x in valid) < 0.9 * len(valid):
        raise ValueError("non-numeric")
    if t in ["nominal", "ordinal"] and len(set(valid)) > 65:
        raise ValueError("categorical cardinality")
    result = {"field": k, "type": t}
    if agg in AGG:
        result["aggregate"] = agg
    if item.get("timeUnit") in ["year", "month", "yearmonth", "day", "date", "yearmonthdate", "hours"]:
        result["timeUnit"] = item["timeUnit"]
    if item.get("bin"):
        result["bin"] = True
    if item.get("sort") in ("descending", "ascending", "-y", "-x", "y", "x"):
        result["sort"] = item["sort"]
    return result


def reducing(obj, datazip):
    if not isinstance(obj, dict) or "mark" not in obj or not isinstance(obj.get("data"), dict):
        raise ValueError("schema")
    mark = obj["mark"] if isinstance(obj["mark"], dict) else {"type": obj["mark"]}
    if mark["type"] not in MARKS:
        raise ValueError("unsupported mark")
    enc = obj.get("encoding", {})
    if not all(isinstance(enc.get(k), dict) for k in ("x", "y")):
        raise ValueError("not xy")
    if any(k in enc for k in ("row", "column", "facet", "x2", "y2")):
        raise ValueError("multi-axis")
    values = in_archive(datazip, obj["data"])
    if not isinstance(values, list) or not 3 <= len(values) <= 12000:
        raise ValueError("length")
    if not all(isinstance(v, dict) for v in values):
        raise ValueError("type")
    axes = {k: axis(enc[k], values, "nominal") for k in ("x", "y")}
    for k in ["color", "size"]:
        if isinstance(enc.get(k), dict) and enc[k].get("field"):
            axes[k] = axis(enc[k], values, "nominal" if k == "color" else "quantitative")
            if k == "color" and axes[k]["type"] in ("nominal", "ordinal"):
                if len(set(v.get(axes[k]["field"]) for v in values)) > 25:
                    raise ValueError("legend")
    fields = sorted({a["field"] for a in axes.values() if "field" in a})
    if not fields:
        raise ValueError("empty")
    observations = [{k: number(v.get(k)) for k in fields} for v in values]
    if any(isinstance(v, (dict, list)) or len(str(v)) > 240 for obs in observations for v in obs.values()):
        raise ValueError("unbounded")
    style = dict(mark=mark["type"])
    color = mark.get("color") or mark.get("fill") or (enc.get("color") or {}).get("value")
    if isinstance(color, str) and HEX.fullmatch(color) and "color" not in axes:
        style["color"] = color
    if type(mark.get("opacity")) in (int, float) and 0.1 <= mark["opacity"] <= 1:
        style["opacity"] = mark["opacity"]
    for k in ("x", "y"):
        scale = enc[k].get("scale") or {}
        if axes[k]["type"] == "quantitative" and isinstance(scale.get("zero"), bool):
            style["zero_" + k] = scale["zero"]
        cfg = enc[k].get("axis") or {}
        if isinstance(cfg.get("grid"), bool):
            style["grid_" + k] = cfg["grid"]
        if k == "x" and type(cfg.get("labelAngle")) in (int, float):
            style["angle"] = min(90, max(-90, cfg["labelAngle"]))
    return axes, observations, style


def draw(axes, obs, style, path):
    import vl_convert as vl

    p = {
        "width": 480,
        "height": 300,
        "data": {"values": obs},
        "encoding": {},
        "mark": {"type": style["mark"]},
        "config": {"axis": {"labelLimit": 115}},
    }
    for k in ("color", "opacity"):
        if k in style:
            p["mark"][k] = style[k]
    for key, axis_desc in axes.items():
        a = dict(axis_desc)
        if key in ("x", "y"):
            if "zero_" + key in style and a["type"] == "quantitative":
                a["scale"] = {"zero": style["zero_" + key]}
            cfg = {}
            if "grid_" + key in style:
                cfg["grid"] = style["grid_" + key]
            if key == "x" and "angle" in style:
                cfg["labelAngle"] = style["angle"]
            if cfg:
                a["axis"] = cfg
        p["encoding"][key] = a
    svg = vl.vegalite_to_svg(p, vl_version="5.21", allowed_base_urls=[], show_warnings=False)
    if "role-mark" not in svg or 'role="graphics-symbol"' not in svg:
        raise ValueError("no marks")
    labels = re.findall(r'<g class="mark-text role-axis-label".*?>(.*?)</g>', svg, re.S)
    txt = re.findall(r"<text .*?>(.*?)</text>", "".join(labels), re.S)
    trimmed = sum("…" in v for v in txt)
    size = re.search(r'width="(\d+)" height="(\d+)"', svg)
    if not size or max(map(int, size.groups())) > 2200:
        raise ValueError("overflow")
    path.write_bytes(vl.svg_to_png(svg, scale=1.25))
    # Chart design checks, not a general truthfulness score.
    return dict(
        axis_ellipsis=trimmed / max(1, len(txt)),
        nonzero_requested=float(
            style["mark"] in ("bar", "area")
            and any(style.get("zero_" + k) is False and axes[k]["type"] == "quantitative" for k in ("x", "y"))
        ),
        nominal_path=float(style["mark"] in ("line", "area") and axes["x"]["type"] == "nominal"),
    )


def prompt(axes, obs):
    visible = {}
    for k in sorted(obs[0]):
        vals = [v[k] for v in obs if v[k] is not None]
        visible[k] = {"unique": len(set(vals)), "sample": [str(x)[:42] for x in vals[:4]]}
    return (
        "Choose a clear and faithful chart for this table. The encoded fields are fixed."
        " Output a single JSON object only. Required key mark: one of bar, line, circle, point,"
        " area, rect, square. Optional overrides: color (hex #RRGGBB if no color field), opacity (0.1 to 1),"
        " zero_x and zero_y (boolean quantitative axis starts at zero), grid_x and grid_y (boolean),"
        " angle (x label angle -90 to 90 degrees). Prefer Vega-Lite defaults. Omit unused keys."
        f"\nEncoding: {dump(axes)}\nRows: {len(obs)}\nColumns: {dump(visible)}"
    )


def archive(path, official):
    with ZipFile(path) as z:
        data = ZipFile(RAW / "vldata.zip") if official else z
        try:
            for n, info in enumerate(z.infolist()):
                if (
                    not info.filename.lower().endswith((".json", ".vl"))
                    or info.file_size > 1_200_000
                    or (official and "/examples/specs/" not in info.filename)
                ):
                    continue
                raw = z.read(info)
                if b'"mark"' not in raw or b'"encoding"' not in raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8-sig"))
                    if not isinstance(obj, dict) or "vega-lite" not in obj.get("$schema", ""):
                        continue
                    axes, obs, style = reducing(obj, data)
                    yield n, axes, obs, style, bool(obj.get("transform"))
                except (
                    ValueError,
                    AttributeError,
                    KeyError,
                    UnicodeError,
                    TypeError,
                    csv.Error,
                    OverflowError,
                ):
                    continue
        finally:
            if official:
                data.close()


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    rows, seen, edge, count = [], set(), {}, Counter()
    for path in sorted((RAW / "vis").glob("*.zip")) + [RAW / "vl.zip"]:
        official = path.name == "vl.zip"
        name = path.relative_to(RAW).as_posix()
        meta = json.loads((Path("origin") / (name + ".json")).read_text(encoding="utf-8"))
        author = meta.get("author_hash")
        for n, axes, obs, style, tr in archive(path, official):
            # Drop equivalent tasks repeated across projects. No result-dependent filtering.
            key = uid(axes, obs)
            series = uid(sorted([dump(x) for x in obs]))
            by = "vega:" + series if official else "fit:" + author
            if key in seen or edge.get(series, by) != by:
                count["duplicate"] += 1
                continue
            entry = row(
                "data-viz",
                name,
                n,
                by,
                None,
                year=int(meta["asof"][:4]),
                split="external" if official else None,
                context="",
                task="layout",
                instruction=prompt(axes, obs),
                max_tokens=144,
                view=dict(data=obs, axes=axes, style=style),
                transforms_removed=tr,
            )
            png = WORK / (entry["case"] + "-human.png")
            try:
                checks = draw(axes, obs, style, png)
            except (ValueError, RuntimeError, TypeError, OverflowError):
                count["invalid_render"] += 1
                continue
            seen.add(key)
            edge[series] = by
            entry.update(human=png.as_posix(), quality={"human": checks})
            rows.append(entry)
    print(count, Counter(r["view"]["style"]["mark"] for r in rows), flush=True)
    summarize(rows)
    write(CASES, rows)


def parse_design(response, axes):
    start = response.find("{")
    if start < 0:
        raise ValueError("not JSON")
    # Some answers echo the nested encoding object. Read the top level only, and never
    # import the proposed field bindings, transformations, scripts or data URLs.
    result, _ = json.JSONDecoder().raw_decode(response[start:])
    if isinstance(result.get("mark"), dict):
        spec = result["mark"]
        result = {**spec, **result, "mark": spec.get("type")}
    if result.get("mark") not in MARKS:
        raise ValueError("invalid mark")
    out = {"mark": result["mark"]}
    if "color" not in axes and HEX.fullmatch(str(result.get("color", ""))):
        out["color"] = result["color"]
    for k, lo, hi in [("angle", -90, 90), ("opacity", 0.1, 1)]:
        if type(result.get(k)) in (int, float) and lo <= result[k] <= hi:
            out[k] = result[k]
    for k in ("zero_x", "zero_y", "grid_x", "grid_y"):
        if isinstance(result.get(k), bool):
            out[k] = result[k]
    return out


def render():
    predictions = [{r["case"]: r for r in read(f"work/chart-{name}.jsonl")} for name in ("q4", "q25")]
    out, counts = [], Counter()
    for rec in read(CASES):
        for k in ("instruction", "max_tokens", "task", "context"):
            rec.pop(k)
        view = rec.pop("view")
        axes, obs, original = view["axes"], view["data"], view["style"]
        key = rec["case"]
        rec["styles"] = {"human": original}
        for tag, model, source in zip(("ai", "alternative"), ("q4", "q25"), predictions):
            if key not in source:
                continue
            path = WORK / f"{key}-{tag}.png"
            try:
                style = parse_design(source[key]["raw"], axes)
                checks = draw(axes, obs, style, path)
            except (ValueError, TypeError, RuntimeError, OverflowError):
                counts["invalid_" + tag] += 1
                continue
            rec[tag] = path.as_posix()
            rec["quality"][tag] = checks
            rec["styles"][tag] = style
            rec["model" if tag == "ai" else "alt_model"] = model + "-chart"
        if "ai" not in rec:
            continue
        counts["same_mark"] += int(rec["styles"]["ai"]["mark"] == original["mark"])
        if rec["split"] in ("test", "external"):
            for tag in ("human", "ai"):
                # Only the selected mark survives this stress test.
                path = WORK / f"{key}-plain-{tag}.png"
                try:
                    draw(axes, obs, dict(mark=rec["styles"][tag]["mark"]), path)
                    rec["plain_" + tag] = path.as_posix()
                except (ValueError, RuntimeError):
                    pass
        out.append(rec)
    print(counts)
    summarize(out)
    write("work/chart.jsonl.gz", out)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "render"))
    if p.parse_args().stage == "prepare":
        prepare()
    else:
        render()
