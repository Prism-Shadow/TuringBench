import copy

import pytest

from turingbench.essay_content_review import REVIEW_DIR, load_reviews
from turingbench.io import Invalid, digest, write


def fixture(tmp_path):
    plan = {'fixture': True}
    finding = {'quote': '这是合成测试中的事件', 'reason': '这是合成测试判断'}
    rows = [{'source_id': 'fixture', 'final_text': '这是合成测试中的事件',
             'quality': {'prediction': {'unsupported_details': [finding, {'reason': '另一未审疑点'}]}}}]
    review = {'schema': 'essay-generated-content-review/1', 'review_id': 'fixture-review',
              'reviewer_alias': 'fixture-human', 'received_date': '2026-12-06',
              'plan_sha256': digest(plan), 'review_method': 'unblinded_chat_adjudication',
              'scope': 'specific_findings_only', 'private_receipt_sha256': 'a' * 64,
              'judgments': [{'source_id': 'fixture', 'final_text_sha256': digest(rows[0]['final_text']),
                             'finding_index': 0, 'finding_sha256': digest(finding), 'issue_summary': '合成疑点',
                             'verdict': 'confirmed_defect', 'comment': '合成测试，不是真人意见'}]}
    path = tmp_path / REVIEW_DIR / 'fixture.json'
    write(path, review)
    return plan, rows, review, path


def test_attaches_only_explicit_finding_without_mutating_scores_or_other_runs(tmp_path):
    plan, rows, _, _ = fixture(tmp_path)
    before = copy.deepcopy(rows)
    result = load_reviews(tmp_path, plan, rows)
    assert len(result['fixture']) == 1 and result['fixture'][0]['finding_index'] == 0
    assert rows == before
    assert not load_reviews(tmp_path, {'different_run': True}, rows)['fixture']
    public = [{'source_id': 'fixture', 'final_text_sha256': digest(rows[0]['final_text']), 'unsupported_detail_count': 2}]
    assert load_reviews(tmp_path, plan, public) == result


@pytest.mark.parametrize('field,value,error', [
    ('final_text_sha256', 'b' * 64, 'different generated draft'),
    ('finding_sha256', 'b' * 64, 'different model finding'),
    ('finding_index', 2, 'outside the model findings'),
])
def test_rejects_stale_or_nonexistent_target(tmp_path, field, value, error):
    plan, rows, review, path = fixture(tmp_path)
    review['judgments'][0][field] = value
    write(path, review)
    with pytest.raises(Invalid, match=error):
        load_reviews(tmp_path, plan, rows)


def test_rejects_counting_one_reviewer_twice(tmp_path):
    plan, rows, review, path = fixture(tmp_path)
    duplicate = copy.deepcopy(review)
    duplicate['review_id'] = 'fixture-second-export'
    write(path.with_name('second.json'), duplicate)
    with pytest.raises(Invalid, match='same reviewer'):
        load_reviews(tmp_path, plan, rows)
