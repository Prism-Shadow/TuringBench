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
