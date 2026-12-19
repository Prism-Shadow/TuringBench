"""Offline CSS Zen Garden study. Never run downloaded PHP, JS, or generated HTML."""

from __future__ import annotations

import argparse
import html
import mimetypes
import os
import re
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from PIL import Image

from .common import RAW, read, row, summarize, write

HOME = "https://benchmark.invalid/"
OUT = Path("work/ui")
JOBS = Path("work/ui-cases.jsonl.gz")


def master(z):
    root = z.namelist()[0]
    source = z.read(root + "includes/masterlist.php").decode("utf-8", "replace")
    for index, name, designer in re.findall(r'array\(\s*"(\d{3})",\s*"([^"\n]+)",\s*"([^"\n]+)",', source):
        css = f"{index}/{index}.css"
        if root + css in z.namelist():
            yield index, html.unescape(name), html.unescape(designer)


def document(z):
    """Fill static text slots, no template interpreter. Same content in every pair."""
    root = z.namelist()[0]
    txt = z.read(root + "lang/en.php").decode("utf-8")
    lang = {}
    for key, value in re.findall(r'^\s*"([\w-]+)"\s*=>\s*(.*?),\s*$', txt, re.M):
        if not value:
            continue
        literal = re.sub(r"""['"]\s*\.\s*\$.*?\s*\.\s*['"]""", "#", value)
        lang[key] = literal[1:-1].replace("\\'", "'")
    doc = z.read(root + "includes/tmpl.php").decode("utf-8")
    doc = doc[doc.index("<body") :]
    listing = "".join(
        '<li><a href="#" class="design-name">'
        + html.escape(name)
        + '</a> by <a href="#" class="designer-name">'
        + html.escape(designer)
        + "</a></li>"
        for _, name, designer in list(master(z))[-8:]
    )
    doc = re.sub(r"<\?php\s*echo getDesignList.*?\?>", lambda _: listing, doc, flags=re.S)
    doc = re.sub(r'<\?php\s*echo \$\w+\["([\w-]+)"\];\s*\?>', lambda m: lang.get(m.group(1), "#"), doc)
    doc = re.sub(r"<\?php.*?\?>", "", doc, flags=re.S)
    assert "The Road to Enlightenment" in doc and "<?" not in doc and "$zen" not in doc
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<link rel="stylesheet" href="style.css"></head>' + doc
    )


def prepare():
    jobs = []
    with ZipFile(RAW / "web.zip") as z:
        document(z)
        root = z.namelist()[0]
        for code, name, designer in master(z):
            assets = []
            for path in sorted(z.namelist()):
                if not path.startswith(root + code + "/") or not path.lower().endswith(
                    (".png", ".jpg", ".gif", ".jpeg")
                ):
                    continue
                try:
                    img = Image.open(BytesIO(z.read(path)))
                    assets.append(
                        (img.width * img.height, path[len(root + code + "/") :], f"{img.width}x{img.height}")
                    )
                except OSError:
                    pass
            choices = ", ".join(f"{n} ({s})" for _, n, s in sorted(assets, reverse=True)[:12])
            prompt = (
                "You are a web designer in a CSS design competition. Write one distinctive, readable, responsive"
                " CSS stylesheet from scratch, under 430 words. Deliver ONLY CSS with no prose or markdown."
                f" Theme: {name}. The page is CSS Zen Garden, a long English article about CSS design."
                " Fixed DOM: body#css-zen-garden > .page-wrapper containing section.intro (header with h1 and h2,"
                " .summary with two paragraphs, .preamble with h3 and three paragraphs), .main (divs .explanation,"
                " .participation, .benefits and .requirements each with h3 and paragraphs, then a footer with links),"
                " and aside.sidebar (.wrapper with three sections, each h3 with a list of links)."
                " The sidebar navigation should be easy to find. Use CSS only. Do not hide text. No remote resources."
                f" Available relative image urls if useful: {choices or 'none'}."
            )
            raw = z.read(root + f"{code}/{code}.css").decode("utf-8", "replace")
            date = re.search(r"Added[^\n]{0,50}?(20[01]\d)", raw[:2000], re.I)
            year = min(2016, int(date[1])) if date else 2016
            jobs.append(
                row(
                    "web-ui",
                    "web.zip",
                    code,
                    "zen:" + designer.strip().casefold(),
                    raw,
                    year=year,
                    context="",
                    instruction=prompt,
                    task="layout",
                    max_tokens=1152,
                )
            )
    summarize(jobs)
    write(JOBS, jobs)


def css_only(output):
    blocks = re.findall(r"```(css)?\s*([\s\S]*?)(?:```|\Z)", output.strip(), flags=re.I | re.M)
    if blocks:
        # Prefer a complete fenced stylesheet, accept a truncated final fence.
        return max((v[1] for v in blocks), key=len)
    return output.strip()


MEASURES = """() => {
 const all = Array.from(document.querySelectorAll('p'));
 const rect = x => x.getBoundingClientRect();
 const pct = pred => all.filter(pred).length / Math.max(1,all.length);
 const w = document.documentElement.clientWidth;
 return {
  scroll_x: Math.max(0,document.documentElement.scrollWidth/w-1),
  small_type: pct(x => parseFloat(getComputedStyle(x).fontSize)<12),
  outside: pct(x => rect(x).right<=0 || rect(x).left>=w || !rect(x).width || !rect(x).height),
  hidden: pct(x => getComputedStyle(x).visibility==='hidden' || getComputedStyle(x).display==='none' ||
              parseFloat(getComputedStyle(x).opacity)===0),
  paragraphs: all.length,
  rules: Array.from(document.styleSheets).reduce((a,s) => a + s.cssRules.length,0)
 }
}"""


@contextmanager
def renderer():
    """Serve only one local theme directory at a time and hold rendering geometry fixed."""
    from playwright.sync_api import sync_playwright

    with ZipFile(RAW / "web.zip") as z, sync_playwright() as pw:
        root = z.namelist()[0]
        page_doc = document(z)
        chrome = os.environ.get("TB_CHROME")
        browser = pw.chromium.launch(executable_path=chrome, headless=True)
        print("Chromium", browser.version, flush=True)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 900}, service_workers="block", java_script_enabled=False
        )
        page = ctx.new_page()
        page.set_default_timeout(10000)

        code = css = ""
        images = True

        def visit(theme, stylesheet, allow_images=True):
            nonlocal code, css, images
            if not re.fullmatch(r"[0-9]{3}", theme):
                raise ValueError("Missing local theme")
            code, css, images = theme, stylesheet, allow_images
            page.set_viewport_size({"width": 1280, "height": 900})
            page.goto(HOME + code + "/", wait_until="load")
            page.evaluate("() => document.fonts.ready.then(()=>true)")
            return page

        def local(route):
            if not images and route.request.resource_type == "image":
                return route.abort()
            url = route.request.url
            if not url.startswith(HOME):
                return route.abort()
            path = unquote(urlsplit(url).path).lstrip("/")
            if path == code + "/":
                return route.fulfill(
                    content_type="text/html; charset=utf-8",
                    body=page_doc,
                    headers={
                        "Content-Security-Policy": "default-src 'none'; img-src 'self' data:; font-src 'self'; style-src 'self'"
                    },
                )
            if path == code + "/style.css":
                return route.fulfill(content_type="text/css; charset=utf-8", body=css)
            if (
                path.startswith(code + "/")
                and root + path in z.namelist()
                and route.request.resource_type in ("image", "font", "stylesheet")
            ):
                return route.fulfill(
                    content_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
                    body=z.read(root + path),
                )
            route.abort()

        ctx.route("**/*", local)
        try:
            yield visit, browser.version
        finally:
            browser.close()


def render(limit=None, demo=False):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(read(JOBS))[:limit]
    if demo:
        ai = {
            r["case"]: dict(raw="body{font: 18px sans-serif;max-width: 700px;margin:auto}", clipped=False)
            for r in jobs
        }
        alt = {}
    else:
        ai = {r["case"]: r for r in read("work/ui-q4.jsonl")}
        alt = {r["case"]: r for r in read("work/ui-q25.jsonl")}
    records = []
    with renderer() as (visit, _):
        for i, rec in enumerate(jobs):
            code, ident = rec["locator"], rec["case"]
            styles = {"human": rec["human"], "ai": css_only(ai[ident]["raw"])}
            if ident in alt:
                styles["alternative"] = css_only(alt[ident]["raw"])
                rec.update(alt_model="q25-css")
            rec.update(model="q4-css", quality={}, clipped=ai[ident]["clipped"])
            for tag, css in styles.items():
                page = visit(code, css)
                check = page.evaluate(MEASURES)
                assert check["paragraphs"] >= 15
                path = OUT / f"{ident}-{tag}.png"
                page.screenshot(path=str(path), animations="disabled")
                rec[tag] = path.as_posix()
                page.set_viewport_size({"width": 390, "height": 844})
                mobile = page.evaluate(MEASURES)
                check["mobile_scroll"] = mobile["scroll_x"]
                check["mobile_outside"] = mobile["outside"]
                rec["quality"][tag] = check
            for key in ["context", "instruction", "max_tokens", "task"]:
                rec.pop(key)
            records.append(rec)
            if i % 20 == 0:
                print(i, "rendered", flush=True)
    if demo:
        print(records[0]["quality"])
        return
    summarize(records)
    write("work/ui.jsonl.gz", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "smoke", "render"])
    stage = p.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "smoke":
        render(2, True)
    else:
        render()
