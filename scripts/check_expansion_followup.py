"""Offline one-item followup form, with synthetic answers discarded after the check."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.expansion_intake import validate_revision
from turingbench.expansion_followup import NEXT
from turingbench.io import Invalid


with TemporaryDirectory() as temporary, sync_playwright() as pw:
    scratch = Path(temporary)
    browser = pw.chromium.launch(channel="chrome", headless=True)
    context = browser.new_context(offline=True, accept_downloads=True, viewport={"width": 1366, "height": 950})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto((ROOT / "private/essay-paired-004/review-002.html").as_uri())
    page.wait_for_selector("#works article")
    assert page.locator("#works article").count() == 1
    assert "只剩王安忆篇" in page.locator("h1").inner_text()
    assert "黑陶篇无需重审" in page.locator("#notice").inner_text()
    assert page.locator("select").input_value() == ""
    page.locator("#finish").click()
    assert page.locator("#message").inner_text()
    page.locator("#reviewer").fill("AUTOMATED_TEST_NOT_HUMAN")
    page.locator("#decision-0").select_option("scope_change")
    page.locator("#finish").click()
    assert "范围" in page.locator("#message").inner_text()
    page.locator("#note-0").fill("Synthetic only: stop before the final paragraph.")
    with page.expect_download() as download:
        page.locator("#finish").click()
    assert "conditions-003" in download.value.suggested_filename
    path = scratch / "synthetic.json"
    download.value.save_as(path)
    result = validate_revision(ROOT, path, NEXT)
    assert list(result["items"]) == ["essay-004-city-memory"]
    page.reload()
    page.wait_for_selector("#works article")
    assert page.locator("#progress").inner_text() == "1 / 1 篇已填写"
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("#works article")
    assert page.locator("#progress").inner_text() == "0 / 1 篇已填写"
    page.locator("#file").set_input_files(path)
    page.wait_for_function("document.querySelector('#progress').textContent==='1 / 1 篇已填写'")
    wrong = json.loads(path.read_text(encoding="utf-8"))
    wrong["proposal_sha256"] = "prior-version"
    bad = scratch / "wrong.json"
    bad.write_text(json.dumps(wrong), encoding="utf-8")
    page.locator("#file").set_input_files(bad)
    page.wait_for_function("document.querySelector('#message').textContent.includes('其他条件版本')")
    try:
        validate_revision(ROOT, bad, NEXT)
        raise AssertionError("Wrong version accepted")
    except Invalid:
        pass
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.screenshot(path=str(ROOT / "outputs/essay-paired-004/review-002-mobile.png"), full_page=True)
    browser.close()
print("One-item review: offline rendering, scope note, export/import, version guard and mobile width passed.")
