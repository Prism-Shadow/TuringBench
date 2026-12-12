"""Headless checks for the file:// public collection reader (requires Playwright)."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
COL=ROOT/'03_curation/collections/public-001'
OUT=ROOT/'outputs/public-reader-check'


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    stats=json.loads((COL/'summary.json').read_text(encoding='utf-8'))
    errors=[];checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        context=browser.new_context(viewport={'width':1440,'height':1000},accept_downloads=True,offline=True)
        page=context.new_page()
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto((COL/'index.html').as_uri(),wait_until='networkidle')
        assert page.locator('#boot-error').is_hidden()
        assert page.locator('.card').count()==stats['quality_candidates'];checks.append('offline embedded data; default quality filter')
        page.screenshot(path=str(OUT/'desktop.png'),full_page=False)
        page.locator('#tier').select_option('')
        assert page.locator('.card').count()==stats['task_cards'];checks.append('all-card filter')
        page.locator('#status').select_option('hold')
        assert page.locator('.card').count()==stats['held_cards'];checks.append('hold-state filter')
        page.locator('#status').select_option('');page.locator('#domain').select_option('fiction')
        assert page.locator('.card').count()==4;checks.append('four canonical fiction windows')
        page.locator('#domain').select_option('');page.locator('#search').fill('朱自清')
        assert page.locator('.card').count()==5;checks.append('author search')
        page.locator('[data-id="pub-essay-beiying"]').click()
        with page.expect_download() as dl:page.locator('#export-input').click()
        file=OUT/'generation-task.json';dl.value.save_as(str(file));bundle=json.loads(file.read_text(encoding='utf-8'))
        assert set(bundle)=={'prompt','output_language','materials'}
        assert not any(x in json.dumps(bundle,ensure_ascii=False) for x in ['朱自清','背影','wikisource','pub-essay'])
        checks.append('download excludes author, original title, source URL, meaningful ID')
        page.locator('#detail summary').first.click()
        assert '我与父亲' in page.locator('#detail .reference').inner_text()
        assert '我與父親' not in page.locator('#detail .reference').inner_text()
        checks.append('public reference uses simplified display')
        page.locator('#search').fill('zero-match-sentinel')
        assert page.locator('.card').count()==0 and '没有匹配' in page.locator('#detail').inner_text();checks.append('empty search result')
        page.locator('#reset').click();assert page.locator('.card').count()==stats['quality_candidates']
        page.locator('[data-tab="coverage"]').click();assert page.locator('#coverage tbody tr').count()==24;checks.append('24-domain coverage')
        page.locator('[data-tab="screening"]').click();assert page.locator('#screening tbody tr').count()>=10;checks.append('screening evidence visible')
        page.locator('[data-tab="method"]').click();assert '经典作品' in page.locator('#method').inner_text();checks.append('method and contamination guidance')
        page.locator('[data-tab="catalog"]').click();page.locator('#tier').select_option('');page.locator('#domain').select_option('poster')
        held_downloads=[];page.on('download',lambda d:held_downloads.append(d.suggested_filename))
        page.locator('#export-input').click();assert '暂缓' in page.locator('#toast').inner_text()
        assert not held_downloads;checks.append('held card cannot export')
        page.locator('#detail summary').first.click()
        assert page.locator('#detail img').evaluate('(e)=>e.complete && e.naturalWidth>0');checks.append('local original poster preview')
        page.locator('#reset').click();page.locator('.card').first.click()
        page.locator('#toast').wait_for(state='hidden')
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(OUT/'mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1');checks.append('390px mobile without horizontal overflow')
        assert not errors;checks.append('no JavaScript page errors')
        report={'checks':checks,'passed':len(checks),'page_errors':errors,'offline':True}
        (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False))
        browser.close()
