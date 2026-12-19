"""Capture real rendered artifacts; submitted HTML never gets shell execution."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from .io import Invalid, sha256, write
from .protocol import asset_record


def html_artifact(source: Path, task: dict, output: Path, producer: dict) -> Path:
    from playwright.sync_api import sync_playwright
    from PIL import Image
    if task["output_kind"] not in {"web", "slides"}:
        raise Invalid("HTML rendering is only supported for web/slides tasks")
    if output.exists():
        raise Invalid("Render output already exists")
    markup = source.read_text(encoding="utf-8")
    if len(markup) > 2_000_000:
        raise Invalid("HTML exceeds 2 million characters")
    output.mkdir(parents=True)
    assets, functional = [], []
    with sync_playwright() as p:
        channel = os.environ.get("TURINGBENCH_BROWSER_CHANNEL")
        browser = p.chromium.launch(**({"channel": channel} if channel else {}))
        context = browser.new_context(service_workers="block", accept_downloads=False,
                                      viewport={"width": 1440, "height": 1000})
        context.route("**/*", lambda route: route.abort())
        page = context.new_page()
        page.set_default_timeout(10000)
        page.set_content(markup, wait_until="domcontentloaded", timeout=15000)
        text = page.locator("body").inner_text()
        (output / "visible-text.txt").write_text(text, encoding="utf-8")
        assets.append(asset_record(output / "visible-text.txt", "visible-text", "text"))
        if task["output_kind"] == "slides":
            slides = page.locator("section.slide")
            count = slides.count()
            if not 1 <= count <= 30:
                raise Invalid("Deck must contain 1–30 section.slide elements")
            for i in range(count):
                target = output / f"slide-{i + 1:02d}.png"
                slides.nth(i).screenshot(path=str(target), animations="disabled", timeout=15000)
                with Image.open(target) as im:
                    size = im.size
                assets.append(asset_record(target, f"slide-{i + 1}", "image", width=size[0], height=size[1]))
            page.pdf(path=str(output / "deck.pdf"), print_background=True)
        else:
            for width, height in task["requirements"]["render_viewports"]:
                page.set_viewport_size({"width": width, "height": height})
                target = output / f"viewport-{width}.png"
                page.screenshot(path=str(target), full_page=True, animations="disabled", timeout=15000)
                with Image.open(target) as im:
                    size = im.size
                assets.append(asset_record(target, f"viewport-{width}", "image", width=size[0], height=size[1]))
                functional.append({"viewport": width,
                    "horizontal_overflow": page.evaluate("document.documentElement.scrollWidth > innerWidth"),
                    "controls": page.locator("button,input,select,a[href]").count()})
        version = browser.version
        browser.close()
    write(output / "render-receipt.json", {"renderer": "playwright-chromium", "browser_version": version,
          "source_sha256": sha256(source), "network": "blocked", "functional_observations": functional,
          "note": "Observations alone do not establish functional correctness; task-specific interactions need verification."})
    write(output / "artifact.json", {"schema_version": "1.0", "task_id": task["id"], "kind": task["output_kind"],
          "producer": producer, "assets": assets})
    return output / "artifact.json"


def video_artifact(clip: Path, storyboard: Path, task: dict, output: Path, producer: dict) -> Path:
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise Invalid("ffprobe and ffmpeg are required")
    if output.exists():
        raise Invalid("Video output already exists")
    result = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                             "-of", "json", str(clip.resolve())], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise Invalid("Video cannot be decoded by ffprobe")
    data = json.loads(result.stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise Invalid("No video stream")
    duration = round(float(data["format"]["duration"]) * 1000)
    if not 0 < duration <= 120000:
        raise Invalid("Video duration exceeds pilot bounds")
    output.mkdir(parents=True)
    target = output / "clip.mp4"
    # Re-encode and strip identifying metadata, also verifying that frames decode.
    result = subprocess.run([ffmpeg, "-v", "error", "-i", str(clip.resolve()), "-map_metadata", "-1",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        capture_output=True, timeout=120)
    if result.returncode:
        raise Invalid("Video normalization failed")
    story = output / "storyboard.txt"
    story.write_text(storyboard.read_text(encoding="utf-8"), encoding="utf-8")
    write(output / "artifact.json", {"schema_version": "1.0", "task_id": task["id"], "kind": "video",
          "producer": producer, "assets": [asset_record(story, "storyboard", "text"),
          asset_record(target, "clip", "video", width=streams[0]["width"], height=streams[0]["height"], duration_ms=duration)]})
    return output / "artifact.json"
