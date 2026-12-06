"""Review versions and evidence must survive export without accepting blank/invalid work."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('essay_review', ROOT / 'scripts/essay_review.py')
review_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review_module)


@pytest.fixture(scope='module')
def pack():
    return review_module.make_pack()


def completed_review(pack):
    review = review_module.blank_review(pack)
    review.update(reviewer_alias='test-fixture-not-human', human_attestation=True)
    for row, card in zip(review['rows'], pack['cards']):
        row.update(source_check='verified', quality_score=4, input_fairness='pass', decision='keep',
                   evidence_quote=card['prompt_text'][:25], reason='测试数据，仅校验结构；不是实际人工意见。')
    return review


def test_blank_is_draft_and_never_counts_as_review(pack):
    blank = review_module.blank_review(pack)
    result = review_module.validate_review(blank, pack)
    assert result['complete_rows'] == result['formal_accepted'] == 0
    assert not result['identity_declared']
    assert len(result['pending_rows']) == 10
    with pytest.raises(ValueError, match='Complete all ten'):
        review_module.validate_review(blank, pack, True)


def test_partial_returns_unfinished_items_and_never_promotes(pack):
    review = completed_review(pack)
    review['rows'][3:] = review_module.blank_review(pack)['rows'][3:]
    result = review_module.validate_review(review, pack)
    assert result['complete_rows'] == 3 and len(result['pending_rows']) == 7
    assert result['formal_accepted'] == result['independently_verified_human_reviews'] == 0


@pytest.mark.parametrize('mutation', ['pack', 'snapshot', 'duplicate', 'extra', 'score_bool', 'score_range'])
def test_rejects_tampered_or_incompatible_reviews(pack, mutation):
    review = completed_review(pack)
    if mutation == 'pack':
        review['pack_sha256'] = '0' * 64
    elif mutation == 'snapshot':
        review['rows'][0]['snapshot_sha256'] = '0' * 64
    elif mutation == 'duplicate':
        review['rows'][1] = deepcopy(review['rows'][0])
    elif mutation == 'extra':
        review['formal_accepted'] = 10
    else:
        review['rows'][0]['quality_score'] = True if mutation == 'score_bool' else 6
    with pytest.raises(ValueError):
        review_module.validate_review(review, pack)


@pytest.mark.parametrize('change', [{'evidence_quote': '这句话并不存在于原文或者提示词中'},
                                   {'quality_score': 2}, {'input_fairness': 'revise'},
                                   {'source_check': 'uncertain'}, {'reason': ''}])
def test_incomplete_or_unsupported_keep_not_counted(pack, change):
    review = completed_review(pack)
    review['rows'][0].update(change)
    assert review_module.validate_review(review, pack)['complete_rows'] == 9
    with pytest.raises(ValueError):
        review_module.validate_review(review, pack, True)


def test_complete_fixture_validates_but_is_never_formal_acceptance(pack):
    result = review_module.validate_review(completed_review(pack), pack, True)
    assert result['complete_rows'] == 10 and result['formal_accepted'] == 0


def test_generated_snapshot_is_current_and_blank(pack):
    folder = ROOT / review_module.PACK
    assert json.loads((folder / 'pack.json').read_text(encoding='utf-8')) == pack
    assert json.loads((folder / 'blank-review.json').read_text(encoding='utf-8')) == review_module.blank_review(pack)
    assert json.loads((folder / 'presentation.json').read_text(encoding='utf-8')) == review_module.make_presentation(pack)
    assert len(pack['source_groups']) == 3


def test_pack_version_changes_with_prompt_even_if_source_unchanged(pack):
    modified = deepcopy(pack)
    card = modified['cards'][0]
    original = card.pop('snapshot_sha256')
    card['prompt_text'] += '\n新增约束'
    assert review_module.sha(card) != original


def legacy_review(pack):
    review = completed_review(pack)
    review['schema'] = review_module.SCHEMA
    del review['general_feedback'], review['presentation_sha256']
    return review


def test_legacy_choices_are_preserved_without_new_attestation(pack):
    old = legacy_review(pack)
    original = deepcopy(old)
    result = review_module.validate_review(old, pack)
    assert result['complete_rows'] == 10 and not result['presentation_verified']
    new = review_module.migrate_review(old, pack)
    assert new['rows'] == old['rows'] and new['schema'] == 'essay-curation/2'
    assert not new['human_attestation'] and new['general_feedback'] == ''
    assert old == original


def test_simplified_quote_validates_against_pinned_presentation(pack):
    review = completed_review(pack)
    view = review_module.make_presentation(pack)
    original = pack['cards'][0]['reference_text'][:32]
    converted = view['cards'][0]['reference_text'][:32]
    assert original != converted
    review['rows'][0]['evidence_quote'] = converted
    assert review_module.validate_review(review, pack, True)['complete_rows'] == 10
    review['presentation_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='presentation'):
        review_module.validate_review(review, pack)


def test_general_feedback_cannot_replace_literary_evidence(pack):
    review = completed_review(pack)
    review['general_feedback'] = '建议统一中文的显示字形（测试反馈）'
    review['rows'][0]['evidence_quote'] = ''
    result = review_module.validate_review(review, pack)
    assert result['complete_rows'] == 9 and result['formal_accepted'] == 0


def test_simplification_preserves_source_identity_and_original_text(pack):
    before = deepcopy(pack)
    view = review_module.make_presentation(pack)
    assert pack == before
    for raw, converted in zip(pack['cards'], view['cards']):
        assert raw['source']['url'] == converted['source']['url']
        assert raw['source']['sha256'] == converted['source']['sha256']
        assert raw['reference']['files'] == converted['reference']['files']
        assert raw['snapshot_sha256'] == converted['snapshot_sha256']
    assert '我与父亲' in view['cards'][0]['reference_text']
    assert '我與父親' in pack['cards'][0]['reference_text']
