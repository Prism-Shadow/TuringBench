"""Check two-item revision review, using disposable synthetic answers offline."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.expansion_intake import validate_revision
from turingbench.io import Invalid


with TemporaryDirectory() as temporary, sync_playwright() as pw:
    scratch = Path(temporary)
    browser = pw.chromium.launch(channel="chrome", headless=True)
    context = browser.new_context(offline=True, accept_downloads=True, viewport={"width": 1366, "height": 950})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto((ROOT / "validation/essay-paired-004/review-001.html").as_uri())
    page.wait_for_selector("#works article")
    assert page.locator("#works article").count() == 2
    assert page.locator("#votes tr").count() == 5
    assert page.locator("select").evaluate_all("xs=>xs.map(x=>x.value)") == ["", ""]
    page.locator("#finish").click()
    assert page.locator("#message").inner_text()
    page.locator("#reviewer").fill("AUTOMATED_TEST_NOT_HUMAN")
    page.locator("#decision-0").select_option("scope_change")
    page.locator("#decision-1").select_option("approve")
    page.locator("#finish").click()
    assert "范围" in page.locator("#message").inner_text()
    page.locator("#note-0").fill("Synthetic test only: the final paragraph boundary needs discussion.")
    with page.expect_download() as download:
        page.locator("#finish").click()
    path = scratch / "synthetic-revision.json"
    download.value.save_as(path)
    result = validate_revision(ROOT, path)
    assert len(result["items"]) == 2
    page.reload()
    page.wait_for_selector("#works article")
    assert page.locator("#progress").inner_text() == "2 / 2 篇已填写"
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("#works article")
    assert page.locator("#progress").inner_text() == "0 / 2 篇已填写"
    page.locator("#file").set_input_files(path)
    page.wait_for_function("document.querySelector('#progress').textContent==='2 / 2 篇已填写'")
    wrong = json.loads(path.read_text(encoding="utf-8"))
    wrong["proposal_sha256"] = "old-version"
    bad = scratch / "wrong-version.json"
    bad.write_text(json.dumps(wrong), encoding="utf-8")
    page.locator("#file").set_input_files(bad)
    page.wait_for_function("document.querySelector('#message').textContent.includes('其他条件版本')")
    try:
        validate_revision(ROOT, bad)
        raise AssertionError("Backend accepted a wrong version")
    except Invalid:
        pass
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
print("Revision review, scope clarification, export/import and mobile width passed; synthetic answers discarded.")
