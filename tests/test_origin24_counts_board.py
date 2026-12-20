"""Check offline provenance, reference counts and parity between JavaScript and the published reader."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter

import pytest

from turingbench.origin import counts as c
from turingbench.origin import counts_board as board
from turingbench.origin.catalog import load_json, sha256


def test_every_redistributable_text_pair_is_the_same_archived_measurement():
    excerpts, notices = board.readable()
    assert len(excerpts) == 607
    assert all(len(v["text"]) == 2 and v["url"].startswith("https://") for v in excerpts.values())
    assert all(not v["notice"] or v["notice"] in notices for v in excerpts.values())
    assert all(len(v["traces"]) == 2 and all(len(q) == 2 for q in v["traces"]) for v in excerpts.values())
    assert len(board.domain_order()) == 36
    assert Counter(board.domain_order().values()) == {g: 6 for g in board.FAMILIES}


def test_one_item_is_packed_before_truth_and_rounding_cannot_change_the_counts():
    d = "news"
    ref = c.reference(d)
    item = next(r for r in c.matrix(d) if r["split"] == "test")
    index = board.terms(ref)
    for x in item["x"]:
        cells = c.clues(ref, x)
        scores = dict(
            full=dict(margin=-0.5, tokens=60, corrections=4), **{name: 0 for name in c.leaders(cells)}
        )
        packed = board.single(cells, scores, index)
        assert packed[:5] == [-0.5, scores.get("model"), scores.get("human"), 60, 4]
        assert len(packed[6]) == len(cells)
        for row, (j, k, v, shown) in zip(cells, packed[6], strict=True):
            assert shown == c.measured(v)
            m, h, g, rank = index[str(j)]["cells"][k]
            assert [j, v, m, h, rank] == row and g >= c.MIN_GROUPS
        with pytest.raises(ValueError):
            board.single(cells, {**scores, "other": 1}, index)


def test_quoting_cannot_inject_an_element_or_enable_network():
    html = board.render({"probe": "</script><img src='index'>"})
    assert r"\u003c/script>\u003cimg" in html
    assert "connect-src 'none'" in html and "<script src" not in html


def test_published_board_metadata():
    html = board.DEST.read_text(encoding="utf8")
    text = html.split('<script id="records" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert "<" not in text
    body = json.loads(text)
    assert body["version"] == c.VERSION and body["study"] == sha256(c.SUMMARY)
    assert body["adapter"] == load_json(c.TRAINING)["adapter_sha256"]
    assert [q["id"] for q in body["domains"]] == list(board.domain_order())
    assert sum(len(q["samples"]) for q in body["domains"]) == 30587
    assert all(1 <= r[1] < 2022 for q in body["domains"] for r in q["samples"])
    domains = {d["id"]: d for d in body["domains"]}
    assert sum(len(d.get("shifts", [])) for d in domains.values()) == 120
    for d in domains.values():
        assert set(d["alerts"]) == {"1", "5", "10", "20", "50"}
        for z in d["alerts"].values():
            assert z["human"]["groups"] == z["model"]["groups"] == d["test"]["groups"]
    qa = domains["open-qa"]
    assert qa["reversal"] and "917" in qa["note"]
    assert qa["shifts"][0]["rows"][2]["model"] == 1038
    assert domains["personal-essay"]["alerts"]["10"]["model"]["false"] == 0


PARITY = r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
const {makeReader}=require(process.argv[1]);
const html=fs.readFileSync(process.argv[2],'utf8');
const data=JSON.parse(html.split('<script id="records" type="application/json">')[1].split('</script>')[0]);
const reader=makeReader(data);
let n=0;
for(const d of data.domains){
  assert.equal(reader.alertStream(d,.1,"uncertain"),null);
  assert.equal(reader.alertStream(d,.11,"human"),null);
  for(const prior of [.01,.05,.1,.2,.5])for(const side of ["model","human"]){
    const trigger=reader.alertStream(d,prior,side);
    assert.equal(trigger.prior,prior);
    assert.equal(trigger.side,side);
    assert.equal(trigger.groups,d.test.groups);
  }
  for(const prior of [.5,.1,.01]){
    const p=reader.population(d,prior);
    assert.equal(reader.verify(d,p,prior),true);
    n+=p.items.length;
    if(prior!==.5)continue;
    assert(Math.abs(p.coverage-d.test.coverage)<1e-10);
    const bands=Array.from({length:10},()=>[0,0,0]);
    for(const t of p.items){
      const r=d.samples[t.i][4+t.side], table=reader.showTable(d,r,prior,t.q);
      assert.equal(table.explanation.split("\n").length,2);
      for(const k of ["model","human"]){
        assert.equal(r[k==="model"?1:2]!==null,!!table.leaders[k]);
        if(table.leaders[k])assert.equal(table.leaders[k].confirmed,t.q.checked[k]);
      }
      bands[t.band][t.side]++;
      bands[t.band][2]+=t.q.p;
    }
    bands.forEach(([h,m,s],i)=>{
      const b=d.bands[i];
      assert.equal(h,b?b.human:0);
      assert.equal(m,b?b.model:0);
      if(h+m)assert(Math.abs(s/(h+m)-b.mean_score)<1e-9);
    });
  }
}
assert.equal(n,183522);
"""


def test_thresholds_in_browser_code_and_python_agree_on_every_item_at_three_priors():
    if not (node := shutil.which("node")):
        pytest.skip("Node.js needed for the browser arithmetic test")
    subprocess.run(
        [node, "-e", PARITY, str(board.VIEW / "evidence.js"), str(board.DEST)], check=True, timeout=120
    )


@pytest.mark.skipif(not os.getenv("TB_CHROME"), reason="Optional local browser check uses TB_CHROME")
def test_local_browser_download_and_switch_pair(tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    errors = []
    with sync.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ["TB_CHROME"], headless=True)
        try:
            page = browser.new_page(accept_downloads=True)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "request",
                lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None,
            )
            page.goto(board.DEST.as_uri())
            assert page.locator("#domain option").count() == 36
            page.locator("#readable summary").click()
            assert page.locator("#text .pair").count() == 2
            page.locator("#machine").click()
            page.locator('[data-prior="10"]').click()
            with page.expect_download() as event:
                page.locator("#download-json").click()
            dest = tmp_path / "test.json"
            event.value.save_as(str(dest))
            result = load_json(dest)
            assert result["prior"] == 0.1 and result["side"] == 1 and result["replayed"]
            assert page.locator("#explanation pre").text_content() == result["explanation"]
            page.locator("#domain").select_option("personal-essay")
            page.locator("#query").fill("3")
            page.locator("#jump button").click()
            page.locator("#machine").click()
            page.locator("#stream summary").click()
            assert "36.1%" in page.locator("#stream-text").text_content()
            page.locator("#domain").select_option("open-qa")
            page.locator('[data-bin="0"]').click()
            page.locator("#shift summary").click()
            assert page.locator("#shift-info tbody tr").count() == 4
            assert "1,038" in page.locator("#shift-info").text_content()
            assert "917" in page.locator("#risk-flag").text_content()
            page.locator("#alert-study summary").click()
            for width in (1440, 1070, 834, 815, 565, 390, 320):
                page.set_viewport_size({"width": width, "height": 980})
                assert page.evaluate("()=>document.documentElement.scrollWidth<=innerWidth")
            page.locator('[data-prior="5"]').click()
            assert "5%" in page.locator("#alert-note").text_content()
            page.locator("#domain").select_option("photo")
            assert not page.locator("#shift").is_visible()
            assert page.locator("#shift-info").text_content() == ""
            for width in (1440, 390, 320):
                page.set_viewport_size({"width": width, "height": 980})
                for domain in ("fiction", "photo-32", "speech", "game-cooperation", "reviews"):
                    page.locator("#domain").select_option(domain)
                    page.locator("#full summary").click()
                    page.locator("#calibration summary").click()
                    assert page.evaluate("()=>document.documentElement.scrollWidth<=innerWidth")
                    page.locator("#query").fill("1")
                    page.locator("#jump button").click()
                    assert page.locator("#position b").text_content() == "题号 1"
            assert not errors
        finally:
            browser.close()
