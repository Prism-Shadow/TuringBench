import copy
import importlib.util
import json
from pathlib import Path

import pytest
from turingbench.io import Invalid, write
from turingbench.pipeline import (calibration_report, disposition, normalize_preference,
    question_hash, questions, repair_issue_fields, review_queue, review_validate, save_review, score_dimensions, validate)

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('seed_builder',ROOT/'scripts'/'build_pipeline.py')
builder=importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)


@pytest.fixture()
def corpus(tmp_path):
    builder.build(tmp_path)
    return tmp_path


def review(q, ident='fixture-reviewer-1', kind='human', decision='accept'):
    return {'question_id':q['id'],'question_sha256':q['content_sha256'],
            'reviewer_id':ident,'reviewer_kind':kind,'reviewer_version':'test-fixture',
            'decision':decision,'ratings':{k:4 for k in ('clarity','solvability','scorability','preference_relevance','diversity')},
            'issues':[] if decision=='accept' else [{'field':'prompt','quote':q['prompt'][:12],'reason':'Test-only issue'}],
            'rationale':'Synthetic unit-test review; not actual human evidence',
            'created_at':'2026-12-03T12:00:00+00:00'}


def test_full_domain_coverage_and_source_isolation(corpus):
    report=validate(corpus)
    assert report['domains']==24 and report['candidate_questions']==1200
    assert set(report['by_domain'].values())=={50}
    assert report['by_split']=={'train':720,'val':240,'test':240}
    groups={}
    for q in questions(corpus):
        assert groups.setdefault(q['source_group'],q['split'])==q['split']


def test_content_change_invalidates_hash(corpus):
    path=corpus/'02_questions/writing/fiction/questions/fiction-001.json'
    q=json.loads(path.read_text(encoding='utf-8')); q['prompt']+=' change'
    write(path,q)
    with pytest.raises(Invalid,match='revision'): validate(corpus)


def test_source_group_leakage_is_rejected(corpus):
    path=corpus/'02_questions/writing/fiction/questions/fiction-001.json'
    q=json.loads(path.read_text(encoding='utf-8')); q['split']='test'; q['content_sha256']=question_hash(q)
    write(path,q)
    with pytest.raises(Invalid,match='crosses splits'): validate(corpus)


def test_ai_cannot_promote_itself(corpus):
    q=next(q for q in questions(corpus) if q['family']=='writing')
    assert disposition(q,[review(q,'model-1','model')])=='needs_human_review'
    rs=[review(q),review(q,'fixture-reviewer-2'),review(q,'model-1','model')]
    assert disposition(q,rs)=='accepted'
    assert disposition(q,rs[:2])=='needs_ai_review'


def test_reviewer_repetition_and_disagreement(corpus):
    q=questions(corpus)[0]
    with pytest.raises(Invalid,match='independent'): disposition(q,[review(q),review(q)])
    assert disposition(q,[review(q),review(q,'fixture-reviewer-2',decision='reject')])=='needs_adjudication'


def test_unsupported_environment_blocks_acceptance(corpus):
    q=next(q for q in questions(corpus) if q['family']=='behavior')
    assert disposition(q,[review(q),review(q,'fixture-reviewer-2'),review(q,'model-1','model')])=='needs_environment'


def test_reviews_bind_revision_and_evidence(corpus):
    q=questions(corpus)[0]
    r=review(q,decision='revise'); r['issues'][0]['quote']='not in this question'
    with pytest.raises(Invalid,match='quote'): review_validate(r,q)
    r=review(q); r['question_sha256']='bad'
    with pytest.raises(Invalid,match='revision'): review_validate(r,q)


def test_reviews_are_immutable_and_stale_ones_do_not_approve(corpus):
    q=questions(corpus)[0]; r=review(q)
    save_review(corpus,r)
    with pytest.raises(Invalid,match='already'): save_review(corpus,r)
    r['question_sha256']='old-revision'
    write(corpus/'03_curation'/q['family']/q['domain_id']/'reviews/old-review.json',r)
    report=review_queue(corpus)
    assert not report['accepted_ids'] and len(report['stale_reviews'])==1


def test_quality_gate_and_invalid_scores(corpus):
    rubric=json.loads((corpus/'02_questions/writing/fiction/rubric.json').read_text(encoding='utf-8'))
    scores={d['name']:4 for d in rubric['dimensions']}
    assert score_dimensions(rubric,scores,objective_passed=True)['reward']==100
    scores['任务质量与事实']=2
    assert score_dimensions(rubric,scores,objective_passed=True)['reward']==0
    scores['任务质量与事实']=True
    with pytest.raises(Invalid,match='integers'): score_dimensions(rubric,scores,objective_passed=True)


@pytest.mark.parametrize('strength,preferred',[(-3,'response_1'),(0,'tie'),(1,'response_2')])
def test_import_preserves_human_label_meaning(strength,preferred):
    row={'prompt':'test','response_1':'a','response_2':'b','split':'train','preference_strength':strength}
    result=normalize_preference(row,3)
    assert result['preferred']==preferred
    assert result['response_authorship']=='model' and result['human_likeness_label'] is False


def test_calibration_checks_both_positions_and_full_coverage():
    refs=[{'id':'a','preferred':'response_1'},{'id':'b','preferred':'tie'}]
    predictions=[{'id':'a','forward_preferred':'response_1','reversed_preferred':'response_2'},
                 {'id':'b','forward_preferred':'tie','reversed_preferred':'tie'}]
    report=calibration_report(refs,predictions)
    assert report['both_orders_agreement']==.5 and report['position_consistency']==.5
    with pytest.raises(Invalid,match='complete'): calibration_report(refs,predictions[:1])


def test_release_queue_starts_without_fabricated_humans(corpus):
    report=review_queue(corpus)
    assert not report['accepted_ids'] and report['human_review_records']==0
    assert report['curation_status']=={'needs_human_review':900,'needs_environment':300}


def test_only_literal_unambiguous_issue_fields_can_be_repaired(corpus):
    q=questions(corpus)[0]; r=review(q,decision='revise')
    r['issues'][0]['quote']=q['quality_requirements'][1]
    fixes=repair_issue_fields(r,q)
    assert fixes[0]['to']=='quality_requirements'
    review_validate(r,q)
    r['issues'][0]['quote']='fabricated quote'
    with pytest.raises(Invalid,match='matching'): repair_issue_fields(r,q)


def test_seed_builder_preserves_contributor_edits(corpus):
    path=corpus/'01_domains/writing/fiction/problem.json'
    value=json.loads(path.read_text(encoding='utf-8')); value['gap_hypothesis']='Contributor edit'
    write(path,value)
    builder.build(corpus)
    assert json.loads(path.read_text(encoding='utf-8'))['gap_hypothesis']=='Contributor edit'


def test_new_stage_one_problem_can_be_contributed_before_questions(corpus):
    d=json.loads((corpus/'01_domains/writing/fiction/problem.json').read_text(encoding='utf-8'))
    d['id']='new-problem'
    write(corpus/'01_domains/writing/new-problem/problem.json',d)
    report=validate(corpus)
    assert report['incomplete_domains']==['new-problem']
    with pytest.raises(Invalid,match='target'): validate(corpus,require_full=True)
