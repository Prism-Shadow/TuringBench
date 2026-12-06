"""Offline browser verification; all exported answers are synthetic fixtures."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from playwright.sync_api import sync_playwright
from turingbench.quality_review import validate_review

out=ROOT/'outputs/quality-review-ui-check';out.mkdir(parents=True,exist_ok=True)
bound=json.loads((ROOT/'private/essay-quality-002/review.bundle.json').read_text(encoding='utf-8'))
checks=[];errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    context=browser.new_context(viewport={'width':1440,'height':1000},offline=True,accept_downloads=True)
    page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((ROOT/'private/essay-quality-002/review.html').as_uri())
    assert page.locator('#list button').count()==4
    assert all(x=='' for x in page.locator('select[data-question]').evaluate_all('(xs)=>xs.map(x=>x.value)'))
    checks.append('four new disputes; human answers initially blank')
    page.locator('#export').click();assert '评审代号' in page.locator('#message').inner_text()
    page.locator('#alias').fill('synthetic-ui-fixture');page.locator('#export').click()
    assert '至少一项' in page.locator('#message').inner_text()
    page.locator('select[data-question$="/content"]').select_option('defect')
    page.reload();assert page.locator('select[data-question$="/content"]').input_value()=='defect'
    with page.expect_download() as dl:page.locator('#export').click()
    fixture=out/'synthetic-fixture-review.json';dl.value.save_as(str(fixture))
    result=validate_review(json.loads(fixture.read_text(encoding='utf-8')),bound)
    assert result['answered']==1 and result['partial'] and not result['whole_corpus_accepted']
    checks.append('empty export refused; local draft and one-answer export validate without acceptance')
    page.locator('summary').filter(has_text='真人参照与新材料审核').click()
    assert page.locator('select[data-question$="/familiarity"]').input_value()==''
    assert '鲍尔吉' in page.locator('#detail').inner_text()
    checks.append('full human reference and blank source/familiarity/fairness review')
    page.screenshot(path=str(out/'desktop.png'),full_page=False)
    page.locator('#scope').select_option('regression');assert page.locator('#list button').count()==7
    page.locator('[data-id="essay-next-yu-hongxuefan"]').click()
    assert 'confirmed_defect' in page.locator('#detail').inner_text()
    assert page.locator('select[data-question]').count()==0
    checks.append('old human verdicts read-only, no repeated review questions')
    page.locator('#scope').select_option('controlled');assert page.locator('#list button').count()==12
    assert '不是真人作品' in page.locator('#detail').inner_text()
    page.locator('#scope').select_option('fresh');assert page.locator('#list button').count()==4
    checks.append('controlled examples separate; all fresh works available for missed-defect audit')
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1')
    page.screenshot(path=str(out/'mobile.png'),full_page=False)
    checks.append('390px layout without horizontal overflow')
    page.goto((ROOT/'validation/essay-quality-002/index.html').as_uri())
    assert page.locator('#groups tbody tr').count()==3 and page.locator('#sources tbody tr').count()==4
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1')
    assert not errors
    checks.append('public metadata report offline; no JavaScript errors')
    browser.close()
report={'scope':'Synthetic UI checks only; no real human review was created or imported.',
        'passed':len(checks),'checks':checks,'page_errors':errors}
(ROOT/'validation/essay-quality-002/ui-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
