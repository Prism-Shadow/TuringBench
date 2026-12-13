"""Exercise the offline content-check desk with disposable synthetic answers."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.regeneration_review import BUNDLE, validate
from turingbench.io import read


with TemporaryDirectory() as temporary, sync_playwright() as pw:
    scratch = Path(temporary)
    bundle = read(ROOT / BUNDLE)
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(offline=True, accept_downloads=True, viewport={"width": 1440, "height": 950})
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto((ROOT / "private/essay-paired-004/content-review-001.html").as_uri())
    page.wait_for_selector("[data-panel]:visible")
    assert page.locator("[role=tab]").count() == 4
    assert page.locator("#status-table tr").count() == 5
    assert page.locator("select").count() == 5
    assert page.locator("select").evaluate_all("xs=>xs.every(x=>x.value==='')")
    assert page.locator("[data-panel]:visible select").count() > 0
    page.locator("#finish").click()
    assert "评审代号" in page.locator("#message").inner_text()
    page.locator("#reviewer").fill("AUTOMATED_TEST_NOT_HUMAN")
    page.locator("[data-panel]:visible select").first.select_option("uncertain")
    with page.expect_download() as download:
        page.locator("#partial").click()
    partial = scratch / "synthetic-partial.json"
    download.value.save_as(partial)
    assert validate(bundle, read(partial))["answered_issues"] == 1
    page.locator("#finish").click()
    assert "未填写" in page.locator("#message").inner_text()
    for index in range(4):
        page.locator(f"#tab-{index}").click()
        page.locator(f"#full-{index} summary").click()
        assert page.locator(f"#full-{index} .article-text").is_visible()
        for select in page.locator("[data-panel]:visible select").all():
            select.select_option("uncertain")
    with page.expect_download() as download:
        page.locator("#finish").click()
    final = scratch / "synthetic-final.json"
    download.value.save_as(final)
    assert validate(bundle, read(final))["answered_issues"] == 5
    page.reload()
    page.wait_for_selector("[data-panel]:visible")
    assert page.locator("#progress").inner_text() == "5 / 5 处已填写"
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("[data-panel]:visible")
    assert page.locator("#progress").inner_text() == "0 / 5 处已填写"
    page.locator("#file").set_input_files(final)
    page.wait_for_function("document.querySelector('#progress').textContent==='5 / 5 处已填写'")
    bad = read(final)
    bad["bundle_sha256"] = "other-draft-version"
    wrong = scratch / "wrong.json"
    wrong.write_text(json.dumps(bad), encoding="utf-8")
    page.locator("#file").set_input_files(wrong)
    page.wait_for_function("document.querySelector('#message').textContent.includes('其他稿件')")
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("[data-panel]:visible")
    page.screenshot(path=str(ROOT / "outputs/essay-paired-004/content-review-001-mobile.png"), full_page=True)
    assert not errors, errors
    browser.close()
print("Content review passed: four drafts, five issues, partial/final export, restore/import, version guard, offline/mobile. Synthetic answers discarded.")
