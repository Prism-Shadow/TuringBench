"""Offline replay of link targets in matched designs. No link is followed."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from . import graphic_inputs as graph
from . import webdesign
from .catalog import DATA, save_json, sha256
from .common import read, uid, write

WIDTHS = {1280: 900, 390: 844, 320: 568}
FOLDER = Path("work/link-probe")
DEST = DATA / "link-access.jsonl.gz"
META = DATA / "link-access.json"
SYSTEMS = graph.SYSTEMS
STATES = ("hit", "no_area", "outside", "hidden", "covered")
LAYOUT = (11, 5, 24)
N = sum(LAYOUT)

RESET = """() => {
 const links=[...document.querySelectorAll("a[href]")];
 if (links.length!==40 || links.some((a,i)=>!a.closest(i<11?"p":i<16?"footer":".sidebar")))
   throw Error("unexpected document structure");
 if (document.activeElement?.closest("a")) document.activeElement.blur();
 for (const node of document.querySelectorAll("*")){
   if(getComputedStyle(node).scrollBehavior!=="auto") node.style.setProperty("scroll-behavior","auto","important");
 }
 for (const animation of document.getAnimations()) {
   animation.pause();
   animation.currentTime=0;
 }
 scrollTo({left:0,top:0,behavior:"instant"});
 return [innerWidth,innerHeight,document.styleSheets[0].cssRules.length];
}"""

FUNCTIONS = """const links=[...document.querySelectorAll("a[href]")];
 const rects=(el)=>[...el.getClientRects()].filter(r=>r.width>0 && r.height>0);
 const check=(el)=>{
   const boxes=rects(el);
   if (!boxes.length) return "no_area";
   if(!el.checkVisibility({visibilityProperty:true,opacityProperty:true})) return "hidden";
   let inside=false;
   for(const r of boxes) {
     const l=Math.max(0,r.left),t=Math.max(0,r.top),u=Math.min(innerWidth,r.right),v=Math.min(innerHeight,r.bottom);
     if(!(l<u && t<v))continue;
     inside=true;
     for(const i of [.5,.2,.8])for(const j of [.5,.25,.75]){
       const top=document.elementFromPoint(l+(u-l)*i,t+(v-t)*j);
       if(top && el.contains(top))return "hit";
     }
   }
   return inside?"covered":"outside";
 };"""

PROBE = (
    "() => {"
    + FUNCTIONS
    + """
 const vertical=links.map(a=>{
   const box=rects(a)[0];
   const target=box?scrollY+box.top+box.height/2-innerHeight/2:0;
   scrollTo({left:0,top:target,behavior:"instant"});
   return check(a);
 });
 const centered=links.map(a=>{
   a.scrollIntoView({block:"center",inline:"center",behavior:"instant"});
   return check(a);
 });
 return {vertical,centered};
}"""
)

ACTIVE = (
    "() => {"
    + FUNCTIONS
    + """
 const a=document.activeElement?.closest("a[href]");
 if(!a)return null;
 const index=links.indexOf(a);
 if(index===-1)throw Error("untracked link");
 return [index,check(a),Math.round(scrollX),Math.round(scrollY)];
}"""
)


def policy(keys, states, w, h):
    if len(set(t[0] for t in keys)) != len(keys) or set(states) != {"vertical", "centered"}:
        raise ValueError("Invalid focus sequence or probes")
    if any(not (0 <= i < N and label in STATES) for i, label, _, _ in keys):
        raise ValueError("Unknown link")
    if any(len(v) != N or set(v) - set(STATES) for v in states.values()):
        raise ValueError("Incomplete pointer readings")
    positions = [k for k, _, _, _ in keys]
    results = dict(
        tab=len(positions),
        tab_hit=sum(s == "hit" for _, s, _, _ in keys),
        tab_horizontal=sum(abs(x) > 0 for _, _, x, _ in keys),
        backtrack=sum(a[3] - b[3] > h / 2 for a, b in zip(keys, keys[1:])),
        order_reversal=sum(a > b for a, b in zip(positions, positions[1:])),
        sidebar_step=next((j + 1 for j, i in enumerate(positions) if i >= 16), None),
    )
    for region, lo, hi in (("all", 0, N), ("body", 0, 11), ("footer", 11, 16), ("nav", 16, N)):
        results[region] = {k: dict(Counter(v[lo:hi])) for k, v in states.items()}
        results[region]["tab"] = dict(Counter(s for i, s, _, _ in keys if lo <= i < hi))
    return results


def measure(page, w, h):
    page.set_viewport_size({"width": w, "height": h})
    page.evaluate("() => document.fonts.ready.then(()=>true)")
    width, height, rules = page.evaluate(RESET)
    if width != w or height != h:
        raise ValueError("Wrong viewport")
    if not rules:
        return None
    # Do not scroll a link into view before testing actual sequential focus.
    keys = []
    seen = set()
    for _ in range(48):
        page.keyboard.press("Tab")
        item = page.evaluate(ACTIVE)
        if item is None:
            continue
        if item[0] in seen:
            break
        seen.add(item[0])
        keys.append(item)
        if len(seen) == N:
            break
    return keys


def probe(visit, theme, css, w, h):
    page = visit(theme, css)
    keys = measure(page, w, h)
    if keys is None:
        return None
    # A fresh load clears focus and any nested scroll offsets left by keyboard navigation.
    page = visit(theme, css)
    page.set_viewport_size({"width": w, "height": h})
    page.evaluate("() => document.fonts.ready.then(()=>true)")
    if page.evaluate(RESET)[:2] != [w, h]:
        raise ValueError("Unexpected viewport")
    return policy(keys, page.evaluate(PROBE), w, h)


def jobs():
    return {r["case"]: r for r in read(webdesign.JOBS)}


def answers(system):
    if system in graph.MODELS:
        held = {r["case"]: r for r in graph.jobs()}
        data = graph.load(system, held)
        return {k: v for k, v in data.items() if held[k]["domain"] == graph.WEB}
    return graph.load(system, jobs())


def duplicate_cases():
    return set(
        sorted((k for k, v in jobs().items() if v["split"] == "test"), key=lambda k: uid("check-links", k))[
            :2
        ]
    )


def compute(system, pilot=False):
    base = jobs()
    replies = answers(system)
    wanted = {k for k, v in base.items() if v["split"] == "test" or system not in graph.MODELS}
    if set(replies) != wanted:
        raise ValueError("Missing original stylesheet or reply")
    repeat = duplicate_cases()
    folder = FOLDER / ("pilot" if pilot else "full") / system
    folder.mkdir(parents=True, exist_ok=True)
    begin = monotonic()
    keys = sorted(wanted, key=lambda k: (base[k]["split"] != "test", k))
    with webdesign.renderer() as (visit, browser):
        for i, key in enumerate(keys):
            if pilot and key not in repeat:
                continue
            q = base[key]
            reply = replies[key]
            css = reply["answer"] if system == "human" else webdesign.css_only(reply["answer"])
            inputs = uid(browser, css, WIDTHS, FUNCTIONS, PROBE, RESET, ACTIVE)
            p = folder / (key + ".json")
            if p.exists():
                from .catalog import load_json

                if load_json(p)["inputs"] == inputs:
                    continue
            times = []
            for trial in range(1 + int(key in repeat)):
                trial_results = {}
                for w, h in WIDTHS.items():
                    z = probe(visit, q["locator"], css, w, h) if css.strip() else None
                    trial_results[str(w)] = z
                times.append(trial_results)
            result = dict(inputs=inputs, browser=browser, clipped=bool(reply.get("clipped")), readings=times)
            save_json(p, result)
            if pilot or i % 10 == 0:
                print(
                    system,
                    i + 1,
                    len(keys),
                    round(monotonic() - begin, 1),
                    [
                        (v["tab"], v["tab_hit"], v["all"]["vertical"].get("hit", 0)) if v else None
                        for v in times[0].values()
                    ],
                    "repeat",
                    times[0] == times[-1],
                    flush=True,
                )


def package():
    from .catalog import load_json

    matched = {r["case"]: r for r in read(graph.DEST) if r["domain"] == graph.WEB}
    result = []
    repeated = duplicate_cases()
    browser = set()
    missing = Counter()
    repeats = changed = 0
    for k, r in sorted(jobs().items()):
        row = {t: r[t] for t in ("case", "group", "split", "year")}
        row["systems"] = {}
        for system in SYSTEMS:
            if r["split"] != "test" and system in graph.MODELS:
                continue
            source = load_json(FOLDER / "full" / system / (k + ".json"))
            versions = source["readings"]
            browser.add(source["browser"])
            if len(versions) != 1 + int(k in repeated):
                raise ValueError("Unexpected number of independent loads")
            if not all(v is not None for v in versions[0].values()):
                missing[system] += 1
            if r["split"] == "test":
                earlier = matched[k]["systems"][system]
                if bool(earlier.get("clipped")) != source["clipped"]:
                    raise ValueError("Wrong generation")
            if len(versions) == 2:
                repeats += len(WIDTHS)
                changed += sum(versions[0][str(w)] != versions[1][str(w)] for w in WIDTHS)
            row["systems"][system] = dict(clipped=source["clipped"], views=versions[0])
            if len(versions) == 2:
                row["systems"][system]["repeat"] = versions[1]
        result.append(row)
    if len(browser) != 1 or len(matched) != 32 or repeats != 36:
        raise ValueError("Incomplete navigation check")
    write(DEST, result)
    meta = dict(
        browser=next(iter(browser)),
        themes=len(result),
        missing=dict(missing),
        viewports=WIDTHS,
        systems=sum(len(r["systems"]) for r in result),
        repeats=repeats,
        changes=changed,
        sha256=sha256(DEST),
    )
    save_json(META, meta)
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=(*SYSTEMS, "package"))
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    if a.system == "package":
        package()
    else:
        compute(a.system, a.pilot)
