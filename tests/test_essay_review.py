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
    assert len(pack['source_groups']) == 3


def test_pack_version_changes_with_prompt_even_if_source_unchanged(pack):
    modified = deepcopy(pack)
    card = modified['cards'][0]
    original = card.pop('snapshot_sha256')
    card['prompt_text'] += '\n新增约束'
    assert review_module.sha(card) != original
