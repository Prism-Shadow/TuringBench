"""Headless UI checks; all exported answers are synthetic and never ingested."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--browser-channel", choices=("chrome", "msedge"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel=args.browser_channel)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(args.page.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        assert page.locator(".card").count() == 15
        assert page.locator(".axis select").evaluate_all("els=>els.every(e=>e.value==='')")
        page.locator("#submit").click()
        assert "评审代号" in page.locator("#message").inner_text()
        page.locator("#reviewer").fill("SYNTHETIC_UI_TEST_ONLY")
        page.locator("#independent").select_option("false")
        page.locator("#unassisted").select_option("false")
        page.locator("#seen").select_option("true")
        card = page.locator(".card").first
        for choice in card.locator(".axis select").all():
            choice.select_option("pass")
        card.locator("[data-role=severity]").select_option("none")
        page.locator("#save").click()
        page.reload()
        assert page.locator("#reviewer").input_value() == "SYNTHETIC_UI_TEST_ONLY"
        assert "1 / 15" in page.locator("#progress").inner_text()
        with page.expect_download() as download:
            page.locator("#submit").click()
        final = args.output / "synthetic-final.json"
        download.value.save_as(final)
        result = json.loads(final.read_text(encoding="utf-8"))
        assert len(result["answers"]) == 1 and result["status"] == "final"
        assert not result["independent"] and not result["unassisted"]
        with page.expect_download() as download:
            page.locator("#draft").click()
        draft = args.output / "synthetic-draft.json"
        download.value.save_as(draft)
        bad = dict(result, packet_sha256="0"*64)
        wrong = args.output / "synthetic-wrong-version.json"
        wrong.write_text(json.dumps(bad), encoding="utf-8")
        page.locator("#import").set_input_files(wrong)
        page.wait_for_function("document.querySelector('#message').textContent.includes('导入失败')")
        page.locator("#import").set_input_files(draft)
        page.wait_for_function("document.querySelector('#message').textContent.includes('已导入')")
        block = page.locator(".card").first.locator('[data-axis=factuality]')
        block.locator('[data-role=choice]').select_option('fail')
        page.locator(".card").first.locator('[data-role=severity]').select_option('major')
        block.locator('[data-role=source]').fill('M9999')
        block.locator('[data-role=note]').fill('Synthetic invalid evidence check')
        page.locator('#submit').click()
        assert '编号不存在' in page.locator('#message').inner_text()
        page.locator('#next').click()
        assert '2 / 15' in page.locator('#position').inner_text()
        assert page.locator('.card').nth(1).is_visible()
        page.screenshot(path=str(args.output / 'desktop.png'), full_page=False)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=str(args.output / 'mobile.png'), full_page=False)
        assert not errors, errors
        browser.close()
    print(json.dumps({"status": "passed", "checks": ["empty_choices", "partial_export", "local_restore",
        "draft_roundtrip", "wrong_version", "invalid_evidence", "navigation", "mobile_width", "no_js_errors"],
        "human_reviews_created": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
