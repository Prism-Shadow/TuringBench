"""Exercise the optional local reader without opening a real research workspace."""

from __future__ import annotations

import hashlib
import http.client
import json
import sqlite3
import threading
from contextlib import closing
from http.server import ThreadingHTTPServer

import pytest

from turingbench.origin import materials, pair_index, pairbook
from turingbench.origin.common import write


def test_offsets_have_no_text_and_fail_closed_after_inputs_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key, domain = "a" * 24, "error-recovery"
    public = tmp_path / "public"
    monkeypatch.setattr(pair_index, "DATA", public)
    first = dict(split="dev", case="b" * 24, domain=domain)
    record = dict(case=key, split="train", domain=domain)
    private = tmp_path / "work/workflows.jsonl.gz"
    shared = public / f"{domain}.jsonl.gz"
    write(private, [first, dict(record, human="a fixture", ai="another fixture")])
    write(shared, [record])
    _, pos, digest = list(pair_index.lines(private))[1]
    _, off, shash = next(pair_index.lines(shared))
    with closing(sqlite3.connect(":memory:")) as db:
        pair_index.layout(db)
        db.execute(
            "INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?)", (domain, key, "train", 1, pos, digest, off, shash)
        )
        assert "fixture" not in "".join(db.iterdump())
        result = pair_index.lookup(db, domain, "train", 1)
        assert result[1] == record and result[2]["ai"] == "another fixture"
        assert pair_index.lookup(db, domain, case=key) == result
        for kwargs in (dict(index=True), dict(index=0), dict(case="bad"), dict(split="test", index=1)):
            with pytest.raises(ValueError):
                pair_index.lookup(db, domain, **kwargs)
        write(private, [first, dict(record, human="changed", ai="another fixture")])
        with pytest.raises(ValueError):
            pair_index.lookup(db, domain, case=key)
        with pytest.raises(ValueError):
            pair_index.inside(private.parent, shared)


def test_local_lookup_requires_this_session_and_never_accepts_a_path(monkeypatch):
    monkeypatch.setattr(pair_index, "connect", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(materials, "pair", lambda db, domain: {"number": 3, "domain": domain})
    page = pairbook.render(dict(domains=[], splits=[], test="</script>"))
    assert b"\\u003c/script>" in page and b"/*__" not in page
    secret = hashlib.sha256(b"local test fixture").hexdigest()
    with ThreadingHTTPServer(("127.0.0.1", 0), pairbook.session_handler(page, secret)) as server:
        host = f"127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path="/pair", query=None, token=secret):
            with closing(http.client.HTTPConnection(host, timeout=5)) as connection:
                headers = {
                    "Origin": "http://" + host,
                    "X-Origin24": "local",
                    "Content-Type": "application/octet-stream",
                    "X-Reader": token,
                }
                connection.request("POST", path, json.dumps(query or {"domain": "fiction"}), headers)
                response = connection.getresponse()
                assert response.getheader("Cache-Control") == "no-store"
                return response.status, json.loads(response.read())

        try:
            assert request() == (200, {"domain": "fiction", "number": 3})
            assert request(token="")[0] == 403
            assert request(path="/api/analyze")[0] == 403
            assert request(query={"domain": "fiction", "file": "test.txt"})[0] == 400
            assert request(query={"domain": "wrong"})[0] == 400
        finally:
            server.shutdown()
            thread.join(3)


def test_dynamic_media_are_only_known_formats_and_predictions_are_test_only():
    assert materials.binary(b"fLaChello").startswith("data:audio/flac;base64,")
    with pytest.raises(ValueError):
        materials.binary(b"<svg/>")
    for stage in ["dev", "cal", "train", "external"]:
        assert materials.predictions("fiction", {"split": stage}, [1, 0]) == []


def test_rebuilt_workspace_allows_its_own_build_and_excludes_public_tree(tmp_path, monkeypatch):
    for child in ("raw", "work", "build"):
        (tmp_path / child).mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pair_index, "ROOT", tmp_path / "build")
    pair_index.workspace(tmp_path)
    monkeypatch.setattr(pair_index, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        pair_index.workspace(tmp_path)


def test_companion_panels_check_both_bodies_and_never_guess_missing_versions():
    from turingbench.origin import genre_reader as reader
    from turingbench.origin import genres as g

    first = " ".join(["One", "pattern", "with", "words"] * 20)
    second = " ".join(["A", "longer", "sequence", "appears"] * 20)
    common = dict(case="ID", group="group", year=2012, archives=["archive"], split="dev")
    raw = dict(**common, human=first, ai=[second] + [None] * 33)
    public = dict(**common, human=g.features(first), ai=[g.features(second)] + [None] * 33)
    texts, vectors, error = reader.checked(public, raw, 0)
    assert error == 0 and texts == [first, second] and len(vectors[1]) == 67
    assert not reader.predictions("books", public, 0, vectors, (0, 1))
    for code in (-1, True, 34, 1, "0"):
        with pytest.raises(ValueError):
            reader.checked(public, raw, code)
    with pytest.raises(ValueError):
        reader.checked(public, {**raw, "year": 2015}, 0)
    with pytest.raises(ValueError):
        reader.checked(public, {**raw, "human": second}, 0)
    assert "采样" in reader.caption(2) and "贪心" in reader.caption(1)
