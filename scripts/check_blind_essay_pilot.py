"""Exercise an isolated test packet. Synthetic responses are never actual study votes."""
import json
from pathlib import Path
import secrets

from playwright.sync_api import sync_playwright
from blind_essay_pilot import ROOT, build, validate_response, summarize


if __name__=='__main__':
    out=ROOT/'outputs/blind-pilot-check';out.mkdir(parents=True,exist_ok=True)
    run=out/('synthetic-'+secrets.token_hex(6))
    build(run/'reviewers',run/'private')
    key=json.loads((run/'private/key.json').read_text(encoding='utf-8'))
    checks,errors=[],[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        context=browser.new_context(viewport={'width':1440,'height':1000},offline=True,accept_downloads=True)
        page=context.new_page();page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto((run/'reviewers/reviewer-1.html').as_uri(),wait_until='networkidle')
        assert page.locator('#boot-error').is_hidden()
        assert page.locator('.pair').count()==2 and page.locator('.text-card').count()==4
        assert not page.locator('#attest').is_checked()
        assert all(x.input_value()=='' for x in page.locator('select').all())
        payload=json.loads(page.locator('#blind-data').text_content())
        assert payload==key['forms'][0]['payload']
        assert not any(x in page.content() for x in ['ai_slot','source_id','pub-essay-','deepseek','朱自清','许地山'])
        checks.append('offline anonymous packets; no author/model metadata or preselected judgments')
        page.screenshot(path=str(out/'desktop.png'),full_page=False)
        with page.expect_download() as d:page.locator('#download').click()
        file=run/'blank.json';d.value.save_as(str(file))
        try:validate_response(json.loads(file.read_text(encoding='utf-8')),payload)
        except ValueError:pass
        else:raise AssertionError('Blank browser response was accepted')
        checks.append('blank download remains an unscored draft')
        page.locator('#reviewer').fill('synthetic-browser-fixture-not-human')
        page.locator('#exposure').select_option('no');page.locator('#attest').check()
        for i,section in enumerate(page.locator('.pair').all()):
            for field in ('quality_a','quality_b'):section.locator(f'[data-field="{field}"]').select_option('4')
            section.locator('[data-field="comparable"]').select_option('yes')
            section.locator('[data-field="more_natural"]').select_option('tie')
            section.locator('[data-field="recognition"]').select_option('none')
            section.locator('[data-field="reason"]').fill('自动化合成测试，不是实际人类评审。')
            section.locator('[data-field="which_ai"]').select_option('unsure' if i==0 else 'B')
            if i==0:
                assert section.locator('[data-field="confidence"]').is_disabled()
            else:
                section.locator('[data-field="confidence"]').select_option('0.7')
                section.locator('[data-field="evidence_slot"]').select_option('B')
                section.locator('[data-field="evidence_quote"]').fill('完全不存在的测试引文')
                assert '真实存在' in section.locator('.checks').inner_text()
                section.locator('[data-field="evidence_quote"]').fill(payload['pairs'][i]['slots']['B'][:16])
        assert '填写完整 2 / 2' in page.locator('#progress').inner_text()
        checks.append('abstention clears confidence; invented quotation flagged')
        page.reload(wait_until='networkidle')
        assert '填写完整 2 / 2' in page.locator('#progress').inner_text()
        checks.append('per-packet autosave survives reload')
        with page.expect_download() as d:page.locator('#download').click()
        file=run/'synthetic-vote.json';d.value.save_as(str(file))
        response=json.loads(file.read_text(encoding='utf-8'))
        validate_response(response,payload)
        summary=summarize(key,[response])
        assert summary['counts']['eligible_judgments']==2
        assert summary['counts']['abstentions']==1 and summary['counts']['decided_judgments']==1
        assert summary['formal_score'] is None
        checks.append('browser export validates; abstention separate from decided accuracy')
        with context.expect_page() as new_page:page.locator('#credits').click()
        credit=new_page.value;credit.wait_for_load_state('domcontentloaded')
        assert '出处与使用说明' in credit.title()
        assert '朱自清' in credit.locator('body').inner_text()
        assert page.locator('#exposure').input_value()=='yes'
        credit.close();checks.append('attribution retained separately; opening it marks source exposure')
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
        page.screenshot(path=str(out/'mobile.png'),full_page=False)
        checks.append('390px mobile without horizontal overflow')
        assert not errors;checks.append('no browser script errors')
        report={'synthetic_inputs_only':True,'checks':checks,'passed':len(checks),'page_errors':errors,
                'actual_human_votes':0,'formal_score':None}
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
        print(json.dumps(report,ensure_ascii=False));browser.close()
