"""Check offline review interactions with disposable, explicitly synthetic votes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
with TemporaryDirectory() as temporary, sync_playwright() as p:
    scratch = Path(temporary)
    browser = p.chromium.launch(channel="chrome", headless=True)
    context = browser.new_context(offline=True, accept_downloads=True, viewport={"width": 1366, "height": 950})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto((ROOT / "validation/essay-paired-004/index.html").as_uri())
    page.wait_for_selector("#work h2")
    assert page.locator("#tabs button").count() == 5
    assert page.locator("#progressText").inner_text() == "0 / 5 篇完成"
    assert all(x == "" for x in page.locator("select").evaluate_all("xs=>xs.map(x=>x.value)"))
    page.locator("#finish").click()
    assert page.locator("#message").inner_text()
    page.locator("#reviewer").fill("AUTOMATED_UI_TEST_NOT_HUMAN")
    for i in range(5):
        page.locator("#tabs button").nth(i).click()
        for key in ("quality", "familiarity", "fairness", "scope"):
            page.locator("#answer-" + key).select_option("unsure")
        page.locator("#note").fill("Automated interface test. Never count as a human review.")
    assert page.locator("#progressText").inner_text() == "5 / 5 篇完成"
    with page.expect_download() as event:
        page.locator("#finish").click()
    exported = scratch / "synthetic-final.json"
    event.value.save_as(exported)
    page.reload()
    page.wait_for_selector("#work h2")
    assert page.locator("#progressText").inner_text() == "5 / 5 篇完成"
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("#work h2")
    assert page.locator("#progressText").inner_text() == "0 / 5 篇完成"
    page.locator("#file").set_input_files(exported)
    page.wait_for_function("document.querySelector('#progressText').textContent==='5 / 5 篇完成'")
    wrong = json.loads(exported.read_text(encoding="utf-8"))
    wrong["catalog_sha256"] = "old-version"
    invalid = scratch / "wrong-version.json"
    invalid.write_text(json.dumps(wrong), encoding="utf-8")
    page.locator("#file").set_input_files(invalid)
    page.wait_for_function("document.querySelector('#message').textContent.includes('其他批次')")
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
print("Offline review interactions, version checks and mobile width passed; synthetic exports discarded.")
