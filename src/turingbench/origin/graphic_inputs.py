"""Held theme and chart designs. No generated source or images enter the public package."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import charts, webdesign
from .catalog import DATA, RESULTS, matrix, save_json, schema, vector
from .challenge_files import MODELS
from .challenge_generate import OUTPUT, read_existing
from .common import read, write
from .pixels import features

HOME = Path("work/graphics")
SOURCE = OUTPUT / "graphics"
HOLD = ("test", "external")
WEB = "web-ui"
PLOT = "data-viz"
TASKS = {"graphics-web": WEB, "graphics-chart": PLOT}
SYSTEMS = ("human", "q4", "q25", *MODELS)
DEST = DATA / "graphics.jsonl.gz"


def jobs():
    for p in (webdesign.JOBS, charts.CASES):
        for job in read(p):
            if job["split"] in HOLD:
                yield job


def load(system, cases):
    if system == "human":
        return {k: dict(answer=r["human"]) for k, r in cases.items()}
    if system in MODELS:
        answers = read_existing(system, cases, SOURCE)
        if set(answers) != set(cases):
            raise ValueError("Incomplete graphics run")
        return answers
    rows = {}
    for label in ("ui", "chart"):
        for r in read(f"work/{label}-{system}.jsonl"):
            if r["case"] in cases:
                rows[r["case"]] = dict(answer=r["raw"], clipped=r["clipped"])
    return rows


def measure(path, domain):
    return vector(schema(domain)["columns"], features(path, domain))


def plot(r, name, system, ans):
    view = r["view"]
    axes = view["axes"]
    try:
        style = view["style"] if system == "human" else charts.parse_design(ans["answer"], axes)
    except (ValueError, TypeError, AttributeError, OverflowError):
        return dict(status="parse")
    out = dict(mark=style["mark"])
    for key, settings in (("full", style), ("limited", dict(mark=style["mark"]))):
        try:
            f = HOME / f"{name}-{key}.png"
            indicators = charts.draw(axes, view["data"], settings, f)
        except (ValueError, TypeError, RuntimeError, OverflowError):
            if key == "full":
                return dict(status="render")
            continue
        out[key] = measure(f, PLOT)
        if key == "full":
            out["checks"] = indicators
    return dict(status="ok", **out)


GEOMETRY = """() => {
 const w = window.innerWidth, h = window.innerHeight;
 const nodes = Array.from(document.querySelectorAll('h1,h2,h3,p,.sidebar'));
 const bounds = (v,hi) => Math.round(Math.max(-1,Math.min(v,hi))*1e6)/1e6;
 const layout = nodes.flatMap(el => {
   const a = el.getBoundingClientRect();
   if(!a.width || !a.height) return [0,0,0,0];
   return [bounds(a.left/w,3),bounds(a.top/h,10),bounds(a.width/w,3),bounds(a.height/h,10)];
 });
 const el = document.querySelector('.sidebar a');
 const a = el.getBoundingClientRect();
 const visible = el.checkVisibility({opacityProperty:true,visibilityProperty:true});
 const within = a.height>0 && a.width>0 && a.right>0 && a.left<w && a.bottom>0 && a.top<2*h;
 return {layout, navigation: Number(visible && within)};
}"""


def web(visit, r, name, system, ans):
    css = ans["answer"] if system == "human" else webdesign.css_only(ans["answer"])
    if not css.strip():
        return dict(status="empty")
    out = dict(status="ok")
    layout = []
    for key, images in (("full", True), ("limited", False)):
        page = visit(r["locator"], css, images)
        checks = page.evaluate(webdesign.MEASURES)
        if checks["paragraphs"] < 15:
            raise ValueError("The fixed article did not load")
        if not checks["rules"]:
            return dict(status="no_rules")
        image = HOME / f"{name}-{key}.png"
        page.screenshot(path=str(image), animations="disabled")
        out[key] = measure(image, WEB)
        if key == "full":
            z = page.evaluate(GEOMETRY)
            layout.extend(z["layout"])
            checks["navigation"] = z["navigation"]
            page.set_viewport_size({"width": 390, "height": 844})
            mobile = page.evaluate(webdesign.MEASURES)
            z = page.evaluate(GEOMETRY)
            layout.extend(z["layout"])
            checks.update(
                mobile_scroll=mobile["scroll_x"],
                mobile_outside=mobile["outside"],
                mobile_navigation=z["navigation"],
            )
            out.update(layout=layout, checks=checks)
    return out


def build(system):
    cases = {r["case"]: r for r in jobs()}
    answers = load(system, cases)
    previous = {r["case"]: r for d in (WEB, PLOT) for r in matrix(d, HOLD)}
    HOME.mkdir(parents=True, exist_ok=True)
    out = []
    identical = changed = 0
    with webdesign.renderer() as (visit, version):
        for i, (k, r) in enumerate(cases.items()):
            name = f"{k}-{system}"
            ans = answers.get(k)
            if ans is None:
                info = dict(status="absent")
            elif r["domain"] == WEB:
                info = web(visit, r, name, system, ans)
            else:
                info = plot(r, name, system, ans)
            if k in previous and system not in MODELS:
                old = previous[k]
                x = next(iter(old["other"].values())) if system == "q25" and "other" in old else None
                if system != "q25":
                    x = old["x"][int(system == "q4")]
                if x is not None:
                    matched = x == info.get("full")
                    identical += int(matched)
                    changed += int(not matched)
            if system != "human" and ans:
                info["clipped"] = ans["clipped"]
            out.append(dict(case=k, system=system, browser=version, **info))
            if (i + 1) % 20 == 0:
                print(i + 1, system, Counter(e["status"] for e in out), flush=True)
    print(system, Counter(e["status"] for e in out), "rechecked", identical, "changed", changed, flush=True)
    write(HOME / f"{system}.jsonl.gz", out)


def package():
    from .classify import artifacts
    from .evidence import table

    cases = {r["case"]: r for r in jobs()}
    base = {r["case"]: r for d in (WEB, PLOT) for r in matrix(d, HOLD)}
    rows = {k: {t: v[t] for t in ("case", "group", "domain", "split", "year")} for k, v in cases.items()}
    checks = Counter()
    drifts = []
    version = set()
    lengths = set()
    for system in SYSTEMS:
        seen = set()
        for v in read(HOME / f"{system}.jsonl.gz"):
            version.add(v.pop("browser"))
            k = v.pop("case")
            if v.pop("system") != system or k in seen or k not in rows:
                raise ValueError("Mismatched render")
            seen.add(k)
            if v["status"] == "ok":
                if "layout" in v:
                    lengths.add(len(v["layout"]))
                if k in base and (system in ("human", "q4") or (system == "q25" and "other" in base[k])):
                    old = (
                        next(iter(base[k]["other"].values()))
                        if system == "q25"
                        else base[k]["x"][system == "q4"]
                    )
                    checks["unchanged" if old == v["full"] else "changed"] += 1
                    if old != v["full"]:
                        ref = artifacts(rows[k]["domain"])[1]
                        original = webdesign.OUT if rows[k]["domain"] == WEB else charts.WORK
                        name = {"human": "human", "q4": "ai", "q25": "alternative"}[system]
                        import numpy as np

                        from .pixels import decode_rgb

                        a = decode_rgb(original / f"{k}-{name}.png")
                        b = decode_rgb(HOME / f"{k}-{system}-full.png")
                        drifts.append(
                            dict(
                                case=k,
                                system=system,
                                pixels_changed=float(np.any(a != b, axis=2).mean())
                                if a.shape == b.shape
                                else None,
                                max_abs=max(abs(x - y) for x, y in zip(old, v["full"], strict=True)),
                                same_decoder_inputs=table(ref, old) == table(ref, v["full"]),
                            )
                        )
            rows[k].setdefault("systems", {})[system] = v
        if seen != set(cases):
            raise ValueError("Missing source")
    if (
        len(version) != 1
        or len(lengths) != 1
        or any(r["systems"]["human"]["status"] != "ok" for r in rows.values())
    ):
        raise ValueError("Reference unavailable")
    write(DEST, rows.values())
    save_json(
        RESULTS / "graphics-inputs.json",
        dict(
            chromium=version.pop(),
            tasks=len(rows),
            matched_original=checks,
            coordinates=lengths.pop(),
            drifts=drifts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*SYSTEMS, "package"))
    args = p.parse_args()
    if args.stage == "package":
        package()
    else:
        build(args.stage)
