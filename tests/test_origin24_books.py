"""The same historical work must support the actual adjacent text, not only the title."""

import hashlib

import pytest

from turingbench.origin import book_history as b
from turingbench.origin.catalog import load_json, sha256


def test_order_and_adjacency_are_distinct():
    assert all(b.match("abccde", "abc", "cde").values())
    assert b.match("abc---def", "abc", "def") == dict(context=True, human=True, ordered=True, adjacent=False)
    assert not b.match("abc", "ab", "bc")["ordered"]
    assert b.match("bcabc", "a", "bc")["ordered"]
    assert not b.match("cba", "a", "b")["ordered"]
    assert b.match("x?b", "x", "b")["adjacent"] is False
    assert b.match(b.letters("x?b"), "x", "b")["adjacent"] is True
    assert b.endings(b"\r\nline\rend") == b"\nline\nend"
    assert b.content_id(b"test\n", "zh") == ("git_blob", hashlib.sha1(b"blob 5\0test\n").hexdigest())
    with pytest.raises(ValueError):
        b.match("abc", "", "a")


def test_gutenberg_versions_are_pinned_and_prior_to_cutoff():
    originals = b.archives()
    points = b.validated()
    assert len(points) == len(originals) == 523
    assert len(b.original_index()) == 4166
    for lang in ("zh", "en"):
        point = next(r for r in points if r["lang"] == lang)
        book = point["book"]
        record = originals[book]
        for key, value in [
            ("created", "2022-01-01T00:00:00Z"),
            ("revision", "1234"),
            ("url", record["url"] + "?additional=1"),
        ]:
            with pytest.raises(ValueError):
                b.check_location({**record, key: value}, book, point["source"], lang)
        with pytest.raises(ValueError):
            b.check_location(record, "99", point["source"], lang)
    s = load_json(b.SUMMARY)
    assert s["anchors"] == sha256(b.EVIDENCE)
    for scope, n, books in [("all", 4166, 523), ("test", 797, 107)]:
        t = b.count(points, scope)
        assert s["coverage"]["all"][scope] == t
        assert t["books"] == t["snapshots"] == books
        assert t["anchored"] == t["n"] == n
        assert t["strict"] == t["alnum"] == dict.fromkeys(b.FIELDS, n)
    assert s["coverage"]["zh"]["all"]["line_equal"] == 0
    assert s["coverage"]["en"]["all"]["line_equal"] == 485
