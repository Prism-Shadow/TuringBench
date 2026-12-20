"""No weights or network required. Exercise the public skill, edit study and ballot."""

import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EDITS = ROOT / "examples/origin24/edits"
SKILL = ROOT / ".agents/skills/turingbench-review/scripts/review.py"


def run_review(tmp_path, *options, ok=True):
    result = subprocess.run(
        [sys.executable, "-X", "utf8", SKILL, "--root", ROOT, "--engine", "reference", *options],
        cwd=tmp_path,
        capture_output=True,
    )
    assert (result.returncode == 0) == ok, result.stderr
    if ok:
        return json.loads(result.stdout)
    assert not result.stdout


def test_reference_review_and_controlled_comparison(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    text = "门口传来一声轻响。他放下手里的剪刀，低头瞧了瞧。鞋尖上，正落着一朵小小的纸花。"
    a.write_text(text, encoding="utf8")
    b.write_text(text.replace("轻响", "闷响"), encoding="utf8")
    report = run_review(tmp_path, a, "--domain", "fiction", "--compare", b, "--prior", "0.2")
    assert text not in json.dumps(report, ensure_ascii=False)
    first, last = report["reports"]
    for r in (first, last):
        assert (r["domain"], r["engine"], r["prior"]) == ("fiction", "reference", 0.2)
        assert r["checks"] and "for_model" in r["evidence"] and "against_model" in r["evidence"]
        if r["flags"]:
            assert r["decision"] == "uncertain"
    delta = report["comparison"]
    assert delta["change_percentage_points"] == pytest.approx(
        100 * (last["probability"] - first["probability"])
    )
    assert delta["decision_changed"] == (first["decision"] != last["decision"])
    assert delta["opposite"] == ({first["decision"], last["decision"]} == {"model", "human"})
    run_review(tmp_path, a, "--compare", b, ok=False)
    run_review(tmp_path, a, "--prior", "1", ok=False)


@pytest.fixture
def study_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EDITS))
    import panel
    import study

    return study, panel


def test_all_edit_conditions(study_modules, capsys):
    study, _ = study_modules
    import cases

    assert cases.render() == (EDITS / "CASES.md").read_text("utf8")
    items = study.samples()
    results = study.verify(items, EDITS / "results.jsonl")
    assert not capsys.readouterr().err
    cpu = study.verify(items, EDITS / "cpu.jsonl")
    assert all(cpu[k]["review"]["decision"] == row["review"]["decision"] for k, row in results.items())
    assert len(results) == 80 and len({v["group"] for v in items.values()}) == 13
    for r in items.values():
        assert ("feedback" in r) == (r["side"] == "ai")
    scores = list(study.summary(items, results))
    assert len(scores) == 6
    for row in scores:
        assert sum(sum(v.values()) for v in row["transitions"].values()) == row["n"] == 16
    assert scores[0]["transitions"]["model"] == dict(model=11, uncertain=2, human=1)
    assert scores[1]["transitions"]["model"] == dict(model=5, uncertain=4, human=5)


def test_originals_match_full_blinded_run(study_modules, tmp_path):
    study, _ = study_modules
    dest = tmp_path / "kit"
    subprocess.run(
        [sys.executable, ROOT / "datasets/bench.py", "export", "text", "test", dest], check=True
    )
    predictions = EDITS / "public-test.jsonl"
    computed = subprocess.check_output([sys.executable, dest / "score.py", dest, predictions])
    assert json.loads(computed)["macro"]["auc"] == pytest.approx(0.9873363841787747)
    key = study.read(dest / "private/key.jsonl")
    scores = {}
    totals = Counter()
    for record, label in zip(study.read(predictions), key, strict=True):
        assert record["line"] == label["line"] and record["domain"] == label["domain"]
        scores[label["case"], label["y"]] = record
        totals[label["y"], record["decision"]] += 1
    assert totals[1, "model"] == 573 and totals[0, "model"] == 1
    items = study.samples()
    results = study.verify(items, EDITS / "results.jsonl")
    for identifier, item in items.items():
        orig = results[identifier, "original"]["review"]
        full = scores[item["case"], int(item["side"] == "ai")]
        assert (orig["decision"], orig["probability"]) == (full["decision"], full["score"])


def test_blind_page_and_order_invariant_ballot(study_modules):
    study, panel = study_modules
    page = panel.build()
    assert page == (EDITS / "blind.html").read_text("utf8")
    embedded = json.loads(page.split('id="materials" type="application/json">')[1].split("</script>")[0])
    assert len(embedded["questions"]) == 16
    trials = panel.tasks()
    responses = []
    for j, q in enumerate(embedded["questions"]):
        assert set(q) == {"token", "domain", "versions"}
        row = trials[q["token"]]
        assert row["case"] not in page
        assert {v["key"]: v["body"] for v in q["versions"]} == panel.candidates(row)
        original, edit = (study.digest(row[k])[:20] for k in ("original", "feedback"))
        responses.append(
            dict(
                token=q["token"],
                order=[edit, original] if j % 2 else [original, edit],
                choice="A" if j % 2 else "B",
                meaning="different" if j == 0 else "same",
            )
        )
    ballot = dict(version=panel.VERSION, ratings=responses)
    scores = panel.summarize(ballot)
    assert scores["all"] == {"feedback": 16} and scores["equivalent_only"] == {"feedback": 15}
    for field, value in (("order", ["x", "x"]), ("choice", "yes"), ("token", responses[2]["token"])):
        invalid = copy.deepcopy(ballot)
        invalid["ratings"][0][field] = value
        with pytest.raises((ValueError, KeyError)):
            panel.summarize(invalid)
