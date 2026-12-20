"""The same chronology decision must hold for both sides and every copy of a case."""

import base64
import gzip
import hashlib

import pytest

from turingbench.origin import page_history as pages
from turingbench.origin import period, period_sources
from turingbench.origin.catalog import load_json, sha256


def test_both_complete_segments_required_in_order():
    def compare(sample):
        return pages.compare(sample, "序言。", "正文！")

    yes = compare("序 言。\n正文！")
    assert all(yes["strict"].values())
    gap = compare("序言。—正文！")
    assert gap["strict"]["ordered"] and not gap["strict"]["adjacent"]
    assert not compare("正文！序言。")["strict"]["ordered"]
    assert not compare("序言。正文")["strict"]["human"]
    assert compare("序言。正文")["relaxed"]["ordered"]
    assert not pages.verify("A", "A", "A")["ordered"]
    assert pages.verify("ABA", "A", "A")["ordered"]
    assert pages.confirmed(dict(copies=[gap])) and not pages.confirmed(dict(copies=[]))
    pages.flags(yes)
    yes["relaxed"]["ordered"] = False
    with pytest.raises(ValueError):
        pages.flags(yes)
    with pytest.raises(ValueError):
        pages.verify("A", "", "A")


def test_archived_locator_and_payload_checks():
    target = "https://www.example.org/n1/2018/Page.html?a=1"
    assert pages.key(target) == pages.key("http://example.org:80/n1/2018/Page.html#x")
    assert pages.key(target) != pages.key("http://example.org/n1/2018/page.html")
    with pytest.raises(ValueError):
        pages.key("http://example.org:8001/n1/2018/page.html")
    data = b"<p>Full article</p>"
    digest = base64.b32encode(hashlib.sha1(data).digest()).decode()
    http = b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\r\n" + data
    record = (
        (
            f"WARC/1.0\r\nWARC-Target-URI: {target}\r\nWARC-Type: response\r\n"
            f"WARC-Date: 2019-04-01T00:00:00Z\r\nContent-Length: {len(http)}\r\n"
            f"WARC-Payload-Digest: sha1:{digest}\r\n\r\n"
        ).encode()
        + http
        + b"\r\n\r\n"
    )
    buf = gzip.compress(record)
    info = dict(
        url="https://data.commoncrawl.org/crawl-data/CC-MAIN-2019-13/example.warc.gz",
        collection="commoncrawl",
        byte_start=11,
        byte_end=10 + len(buf),
        created="20190401000000",
        revision=digest,
    )
    assert pages.cc_record(buf, info) == (target, data)
    for edit in (dict(created="20210101000000"), dict(revision="bad"), dict(byte_start=12)):
        with pytest.raises(ValueError):
            pages.cc_record(buf, {**info, **edit})
    altered = gzip.compress(record.replace(b"Full", b"Part"))
    with pytest.raises(ValueError, match="digest"):
        pages.web_record(dict(info, byte_end=10 + len(altered)), altered, {pages.key(target): "essay/a.html"})
    way = dict(
        info,
        collection="wayback",
        mtime="Mon, 01 Apr 2019 00:00:00 GMT",
        url="https://web.archive.org/web/20190401000000id_/" + target,
    )
    with pytest.raises(ValueError, match="timestamp"):
        pages.web_record(dict(way, mtime="Mon, 01 Apr 2019 00:00:01 GMT"), data, {})


def test_skip_hidden_text():
    pytest.importorskip("bs4")
    text = pages.visible(
        b"<html><head><title>Title</title></head><body><p>Lead</p><script>Missing</script>"
        b"<style>Hidden</style><template>Text</template>Body</body></html>"
    )
    assert text == "LeadBody"


def test_period_registry_extraction_is_unambiguous():
    template = "'data': ['http://data.statmt.org/wmt{}/translation-task/test.tgz'],\n'md5': ['{}']"
    source = "\n".join(template.format(i, "a" * 32) for i in (18, 19, 20))
    assert period_sources.wmt_digests(source) == dict.fromkeys(period_sources.WMT, "a" * 32)
    with pytest.raises(ValueError):
        period_sources.wmt_digests(source + template.format(20, "b" * 32))
    assert sum(period_sources.validated().values()) == 13103


def test_exclusions_cover_whole_pairs_and_actual_training_draws(tmp_path):
    m = load_json(period.SUMMARY)
    assert sha256(period.ELIGIBILITY) == m["eligibility_sha256"]
    all_data, qa, arch = [m["policies"][k] for k in period.POLICIES]
    assert not period.excluded("all")
    weak = period.excluded("qa-verified")
    stricter = period.excluded("archive")
    assert len(weak) == 33 and weak < stricter
    groups, rows = pages.validated()
    stats = load_json(pages.SUMMARY)
    assert sha256(pages.COPIES) == stats["copies"] and sha256(pages.EVIDENCE) == stats["evidence"]
    assert len(groups) >= 206 and len(rows) == 2313
    assert stricter - weak == {k for k, v in rows.items() if not pages.confirmed(v)}
    assert all_data["pairs"]["combined"]["pairs"] == 162252
    assert arch["pairs"]["combined"]["pairs"] == 162252 - len(stricter)
    assert all_data["training"]["table"]["public_rows"] - qa["training"]["table"]["public_rows"] == 30
    assert all(arch["pairs"][domain]["splits"]["test"] > 0 for domain in period.DOMAINS)
    with pytest.raises(ValueError):
        period.policies("unclear")
    with pytest.raises(ValueError):
        period.export(period.RELEASE / "illegal", "archive")
    with pytest.raises(ValueError):
        period.export(tmp_path, "unknown")
    selected = period.inspect_case(min(weak), "open-qa")
    assert selected["policies"] == ("all",) and selected["matched_stages"] == []


def test_period_evaluation_matches_selected_denominators():
    scores = load_json(period.BASE / "scores.json")
    assert scores["selection"] == sha256(period.SUMMARY)
    table = load_json(period.SUMMARY)["policies"]
    for k, result in scores["policies"].items():
        for d, panel in result["changed"].items():
            assert panel["retained"]["pairs"] == table[k]["pairs"][d]["splits"]["test"]
            assert panel["all"]["pairs"] == panel["retained"]["pairs"] + panel["excluded"]["pairs"]
        for engine in result["macro"]["text"].values():
            assert engine["domains"] == 12
            for name in engine["all"]:
                assert engine["retained"][name] - engine["all"][name] == pytest.approx(
                    engine["difference"][name]
                )


def test_article_case_alias_is_only_an_index_hint():
    from turingbench.origin import early_links as ext

    raw = "https://tech.meituan.com/2020/06/29/Sample+Note.html"
    assert ext.path_for(raw).lower() == "/2020/06/29/sample+note.html"
    for other in (
        raw + "#main",
        raw + "?redirect=3",
        raw.replace(".com/", ".com.mx/"),
        raw.replace("Sample", "%53ample"),
    ):
        with pytest.raises(ValueError):
            ext.path_for(other)
    source = {"meituan/a.html": dict(url=raw, asof="2020-06-29")}
    assert ext.aliases(source) == {"/2020/06/29/sample+note.html": "meituan/a.html"}
    source["meituan/b.html"] = dict(url=raw.lower(), asof="2020-06-29")
    with pytest.raises(ValueError, match="Ambiguous"):
        ext.aliases(source)


def test_linked_pairs_need_strict_proof_from_one_capture_and_same_original_split():
    from turingbench.origin import early_links as ext
    from turingbench.origin.common import read

    previous = period.excluded("archive")
    updated = period.excluded("archive-plus")
    extra = ext.evidence()
    assert updated < previous and previous - updated == set(extra)
    assert len(extra) == 216
    assert all(any(c["strict"]["ordered"] for c in captures) for captures in extra.values())
    stale = [
        r for r in read(ext.PAIRS) if not ext.history.confirmed(r) and ext.history.confirmed(r, "relaxed")
    ]
    assert len(stale) == 1 and stale[0]["case"] in updated
    example = "000382cf7db87e1d49bc4ac2"
    item = period.inspect_case(example, ext.DOMAIN)
    assert item["added_in_archive_plus"] and "archive" not in item["policies"]
    revised = ext.extended(item, extra)
    assert "archive-plus" in revised["policies"] and "archive" not in revised["policies"]
    assert revised["reason"] is None and revised["original_reason"] == period.NO_PAGE
    assert revised["split"] == item["split"] == "train"
    with pytest.raises(ValueError):
        ext.extended(dict(item, reason=period.DIFFERENT), extra)


def test_recovered_article_evaluation_counts_each_side_once():
    from turingbench.origin import early_links as ext

    data = load_json(ext.SCORES)
    assert data["selection"] == sha256(ext.OUT)
    assert data["counts"]["added"]["languages"] == {"zh": 51}
    for model in data["models"].values():
        for k, v in model["subsets"].items():
            pairs = data["counts"][k]["pairs"]
            h, m = v["called_model"]
            assert v["scores"]["issued_fpr"] == pytest.approx(h / pairs)
            assert v["scores"]["issued_tpr"] == pytest.approx(m / pairs)
            for side in (0, 1):
                assert sum(v[name][side] for name in ("abstain", "called_human", "called_model")) == pairs
        for field in ("abstain", "called_human", "called_model"):
            items = model["subsets"]
            assert items["expanded"][field] == [
                a + b for a, b in zip(items["original"][field], items["added"][field], strict=True)
            ]
