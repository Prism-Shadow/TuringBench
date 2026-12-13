from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from essay_review_desk import receive
from report_paired_human import final_ballot, summarize
from turingbench.io import Invalid
from turingbench.paired_review import make_pack


@pytest.fixture
def ballot():
    original = "这句仅用于合成测试。"
    item = {"id": "work", "human": original, "conditions": {"materials": ["合成素材"]}}
    e = {"id": "S0001", "start": 0, "end": len(original), "text": original}
    row = {"objective": {"passed": True}, "text": "生成的合成文本。",
           "q": {"human": {"prediction": {"claims": [{"status": "uncertain", "evidence": e}]}}}}
    pack, mapping = make_pack("plan", [item], {"work": row})
    pid = pack["blind"]["pairs"][0]["id"]
    question = pack["facts"]["questions"][0]["id"]
    human_side = next(s for s in ("A", "B") if mapping[pid][s] == "human")
    review = {"schema": "paired-essay-review/1", "version": pack["version"], "alias": "fixture-one", "exposure": "unseen",
              "locked": True, "sealed_at": "2026-01-01T00:00:00.000Z",
              "blind": {pid: {"source": human_side, "preference": "tie", "familiar": "none", "qualityA": "pass",
                             "qualityB": "pass", "fairness": "fair"}},
              "facts": {question: {"verdict": "detail", "note": "private fixture comment"}}}
    return pack, {"version": pack["version"], "mapping": mapping}, review


def test_replaying_earlier_export_keeps_one_final(ballot):
    pack, _, complete = ballot
    draft = {**complete, "locked": False, "sealed_at": None, "facts": {}}
    sealed = {**complete, "facts": {}}
    with TemporaryDirectory(prefix="tb") as tmp:
        archive = Path(tmp)
        for r in (draft, sealed, complete):
            assert receive(r, pack, archive)["registered"] == "snapshot_saved"
        for r in (complete, draft, sealed):
            assert receive(r, pack, archive)["registered"] == "already_received"
        assert len(list(archive.rglob("*.json"))) == 3
    assert final_ballot([complete, draft, sealed, complete], pack) == complete


def test_conflicting_or_missing_answers_need_reconciliation(ballot):
    pack, _, final = ballot
    sealed = {**final, "facts": {}}
    changed = deepcopy(sealed)
    next(iter(changed["blind"].values()))["preference"] = "unsure"
    different_fact = deepcopy(final)
    next(iter(different_fact["facts"].values()))["verdict"] = "brief_gap"
    for submissions in ([sealed], [changed, final], [different_fact, final]):
        with pytest.raises(Invalid):
            final_ballot(submissions, pack)


def test_blind_eligibility_and_private_material_are_kept_separate(ballot):
    pack, key, reader = ballot
    seen = deepcopy(reader)
    seen.update(alias="fixture-two", exposure="seen")
    next(iter(seen["facts"].values()))["verdict"] = "unsure"
    public, desk = summarize(pack, key, 3, [reader, seen])
    assert public["source_identification"] == {"eligible_pairs": 1, "decided": 1, "correct": 1, "undecided": 0}
    assert public["pairs_eligible_for_all_reviewers"] == 0
    assert public["material_judgments"] == 2 and public["material_agreement"] == {"includes_unsure": 1}
    raw = json.dumps(public, ensure_ascii=False)
    for value in ("fixture-one", "fixture-two", "private fixture comment", "这句仅用于合成测试。",
                  pack["blind"]["pairs"][0]["id"], pack["facts"]["questions"][0]["id"]):
        assert value not in raw
    assert desk["facts"][0]["answers"][0]["note"] == "private fixture comment"
