"""Check the offline essay worksheet with synthetic review inputs, never human reviews."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

from essay_review import PACK, ROOT, make_pack, validate_review

OUT = ROOT / 'outputs/essay-review-check'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    pack = make_pack()
    checks, errors = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome', headless=True)
        context = browser.new_context(viewport={'width':1440, 'height':1000}, offline=True,
                                      accept_downloads=True)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto((ROOT/PACK/'index.html').as_uri(), wait_until='networkidle')
        assert page.locator('#boot-error').is_hidden()
        assert page.locator('.essay').count() == 10
        assert page.locator('#title').inner_text() == '背影'
        assert page.locator('#decision').input_value() == ''
        assert not page.locator('#attest').is_checked()
        checks.append('offline load; ten cards; no prefilled human decisions')
        page.screenshot(path=str(OUT/'desktop.png'), full_page=False)

        # Exercise a partial draft using clearly marked synthetic test input.
        page.locator('#reviewer').fill('browser-fixture-not-a-human')
        page.locator('#source-check').select_option('verified')
        page.locator('#quality').select_option('4')
        page.locator('#fairness').select_option('pass')
        page.locator('#decision').select_option('keep')
        page.locator('#quote').fill('完全不存在的自动化引文')
        page.locator('#reason').fill('自动化测试数据，不是实际人类评审。')
        assert '逐字存在' in page.locator('#row-feedback').inner_text()
        checks.append('invented quote stays incomplete')
        page.locator('#quote').fill(pack['cards'][0]['prompt_text'][:25])
        assert '填写完整 1 / 10' in page.locator('#progress').inner_text()
        page.locator('#quality').select_option('2')
        assert '填写完整 0 / 10' in page.locator('#progress').inner_text()
        page.locator('#quality').select_option('4')
        checks.append('keep requires quality gate; valid quote restores completion')
        page.locator('#next').click()
        assert page.locator('#title').inner_text() == '落花生'
        assert page.locator('#decision').input_value() == ''
        page.locator('#prev').click()
        assert page.locator('#decision').input_value() == 'keep'
        page.reload(wait_until='networkidle')
        assert page.locator('#quality').input_value() == '4'
        assert page.locator('#reviewer').input_value() == 'browser-fixture-not-a-human'
        checks.append('per-card values and local progress survive navigation and reload')

        with page.expect_download() as download:
            page.locator('#export').click()
        exported = OUT/'synthetic-review.json'
        download.value.save_as(str(exported))
        draft = json.loads(exported.read_text(encoding='utf-8'))
        result = validate_review(draft, pack)
        assert result['complete_rows'] == 1 and not result['identity_declared']
        assert result['formal_accepted'] == 0
        assert all('reference_text' not in r for r in draft['rows'])
        checks.append('download validates in Python; partial draft never accepts data')

        invalid = json.loads(json.dumps(draft))
        invalid['pack_sha256'] = '0'*64
        bad = OUT/'invalid-version.json'
        bad.write_text(json.dumps(invalid), encoding='utf-8')
        with page.expect_file_chooser() as chooser:
            page.get_by_role('button', name='导入已有记录').click()
        chooser.value.set_files(bad)
        page.wait_for_function("document.getElementById('message').textContent.startsWith('未导入')")
        assert page.locator('#quality').input_value() == '4'
        checks.append('stale import is rejected without overwriting edits')
        invalid = json.loads(json.dumps(draft))
        invalid['rows'][1] = invalid['rows'][0]
        bad.write_text(json.dumps(invalid), encoding='utf-8')
        page.locator('#import-file').set_input_files(bad)
        page.wait_for_function("document.getElementById('message').textContent.includes('重复')")
        checks.append('duplicate rows rejected in browser')

        # Restore the downloaded draft in an independent, empty browser context.
        other = browser.new_context(viewport={'width':1440, 'height':1000}, offline=True)
        fresh = other.new_page()
        fresh.on('pageerror', lambda error: errors.append(str(error)))
        fresh.goto((ROOT/PACK/'index.html').as_uri(), wait_until='networkidle')
        assert fresh.locator('#reviewer').input_value() == ''
        fresh.locator('#import-file').set_input_files(exported)
        fresh.wait_for_function("document.getElementById('message').textContent.startsWith('已导入')")
        assert fresh.locator('#quality').input_value() == '4'
        checks.append('independent blank context; valid same-version import')
        fresh.locator('#reason').fill('导入前需要保留的另一个意见。')
        fresh.on('dialog', lambda dialog: dialog.dismiss())
        fresh.locator('#import-file').set_input_files(exported)
        fresh.wait_for_function("!document.getElementById('import-file').value")
        assert fresh.locator('#reason').input_value() == '导入前需要保留的另一个意见。'
        checks.append('cancelled replacement preserves current review')

        page.set_viewport_size({'width':390, 'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
        page.screenshot(path=str(OUT/'mobile.png'), full_page=True)
        checks.append('390px mobile layout has no horizontal overflow')
        page.goto((ROOT/'03_curation/collections/public-001/index.html').as_uri(), wait_until='networkidle')
        page.get_by_role('link', name='下一步：填写 10 篇散文试审表').click()
        assert page.locator('.essay').count() == 10
        checks.append('collection reader links to working worksheet')
        page.set_viewport_size({'width':1440, 'height':1000})
        page.goto((ROOT/'index.html').as_uri(), wait_until='networkidle')
        page.get_by_role('link', name='填写散文试审表 ↗').click()
        assert page.locator('.essay').count() == 10
        checks.append('root reader links to working worksheet')
        assert not errors
        checks.append('no browser script errors')
        report = {'synthetic_inputs_only':True, 'checks':checks, 'passed':len(checks),
                  'page_errors':errors, 'offline':True, 'formal_human_reviews':0}
        (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False))
        browser.close()
