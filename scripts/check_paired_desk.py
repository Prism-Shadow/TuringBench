"""Exercise the built review page in offline Chrome using disposable synthetic answers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from essay_review_desk import BUNDLE, DESK, ROOT, RUN, frozen, receive, score, validate


pack = frozen(BUNDLE)
with TemporaryDirectory() as scratch, sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome",headless=True)
    ctx = browser.new_context(offline=True,accept_downloads=True,viewport={"width":1360,"height":900})
    page = ctx.new_page()
    errors, network = [], []
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("request",lambda req:network.append(req.url))
    page.goto((ROOT/"validation/essay-paired-003/index.html").as_uri())
    page.locator("#desk").click()
    assert page.url==(DESK/"index.html").as_uri()
    assert page.locator("#nav button").count()==len(pack["blind"]["pairs"])
    assert not any("materials.js" in x for x in network)
    assert page.locator(".essay").count()==2 and min(map(len,page.locator(".essay").all_text_contents()))>100
    assert all(v=="" for v in page.locator("select").evaluate_all("(xs)=>xs.map(x=>x.value)"))
    def check_common(pair):
        common=page.locator("details.common")
        assert common.locator("summary").inner_text()=="共同写作条件"
        assert common.locator("dt").all_text_contents()==["时代背景","叙述视角","篇幅","素材"]
        assert common.locator("ol li").all_text_contents()==pair["common"]["materials"]
    check_common(pack["blind"]["pairs"][0])
    assert page.get_by_label("共同写作条件对 A 篇和 B 篇都公平吗？",exact=True).is_visible()
    page.locator("#save").click()
    assert "代号" in page.locator("#message").inner_text()
    page.locator("#alias").fill("synthetic-ui-fixture")
    page.locator("#exposure").select_option("unseen")
    def choose(key,val):
        page.locator(f'select[data-field="{key}"]').select_option(val)
    choose("source","unsure")
    def download(button,name):
        with page.expect_download() as event:
            page.locator(button).click()
        path=Path(scratch)/name
        event.value.save_as(path)
        return path,json.loads(path.read_text(encoding="utf-8"))
    partial,first=download("#save","partial.json")
    assert validate(first,pack)["blind_pairs_completed"]==0
    page.reload()
    assert page.locator('select[data-field="source"]').input_value()=="unsure"
    page.locator("#seal").click()
    assert "六项" in page.locator("#message").inner_text()
    page.set_viewport_size({"width":390,"height":844})
    page.locator("#mobileTabs button").nth(1).click()
    assert page.locator("article").nth(1).is_visible() and not page.locator("article").first.is_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for idx in range(len(pack["blind"]["pairs"])):
        page.locator("#nav button").nth(idx).click()
        for field,val in {"preference":"tie","source":"unsure","familiar":"none","qualityA":"pass",
                          "qualityB":"unsure","fairness":"fair"}.items():
            choose(field,val)
    _,sealed=download("#seal","sealed.json")
    assert validate(sealed,pack)["locked"]
    key=frozen(RUN/"review-key.json")
    tallies=score(sealed,pack,key)
    assert tallies["source_identification"]["eligible_pairs"]==len(pack["blind"]["pairs"])
    assert tallies["source_identification"]["decided_accuracy"] is None
    assert score({**sealed,"exposure":"seen"},pack,key)["source_identification"]["eligible_pairs"]==0
    page.wait_for_selector('select[data-field="verdict"]')
    for idx,q in enumerate(pack["facts"]["questions"]):
        page.locator("#nav button").nth(idx).click()
        pair=next(p for p in pack["blind"]["pairs"] if p["id"]==q["pair"])
        check_common(pair)
        if q["evidence"]:
            assert page.locator("figcaption strong").inner_text()=="原句"
            assert page.locator("blockquote").text_content()==q["evidence"]["text"]
            assert q["evidence"]["text"] in pair[q["side"]]
        else:
            assert page.locator("blockquote").count()==0
    page.locator("#nav button").first.click()
    assert page.locator('option[value="brief_gap"]').text_content()=="素材应补这条信息"
    assert all(v.startswith("file:") or v.startswith("blob:") for v in network)
    choose("verdict","unsure")
    complete,final=download("#save","with-fact.json")
    assert validate(final,pack)["material_decisions"]==1
    receipts=Path(scratch)/"synthetic-receipts"
    assert receive(final,pack,receipts)["registered"]=="snapshot_saved"
    assert receive(final,pack,receipts)["registered"]=="already_received"
    page.locator("#toggle").click()
    assert page.locator('select[data-field="source"]').is_disabled()
    page.reload()
    assert page.locator('select[data-field="verdict"]').input_value()=="unsure"
    other=browser.new_context(offline=True)
    blank=other.new_page();blank.goto((DESK/"index.html").as_uri())
    blank.locator("#loadFile").set_input_files(complete)
    assert blank.locator('select[data-field="verdict"]').input_value()=="unsure"
    assert not errors,errors
    browser.close()
print("Offline browser checks passed: blank state, no labels loaded, partial export, persistence, mobile navigation, blind lock, material review, deduplication and import. All answers were synthetic.")
