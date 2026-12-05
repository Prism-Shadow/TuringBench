"""Evidence boundaries for the pilot; fixture judgments are never human evidence."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from turingbench.io import Invalid, digest, read, write
from turingbench.pipeline import question_hash, review_validate
from turingbench.pilot_review import (PILOT_REL, export_reviews, heldout_digest, prepare_records,
    read_xlsx, records_from_workbook)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / PILOT_REL


@pytest.fixture
def pilot(tmp_path):
    data = read(PACKET / 'reviewer-data.json')
    write(tmp_path / PILOT_REL / 'reviewer-data.json', data)
    write(tmp_path / PILOT_REL / 'manifest.json', data['manifest'])
    for m in data['materials']:
        write(tmp_path / m['source_path'], m['question'])
        write(tmp_path / PILOT_REL / m['family'] / m['domain_id'] / 'rubric.json', data['rubrics'][m['domain_id']])
    return tmp_path, data


def filled_book(slot='A'):
    book = read_xlsx(PACKET / 'forms' / f'reviewer-{slot}.xlsx')
    cells = book['审核']['cells']
    cells.update({'C5': 'unit-test-only-person', 'C6': '已独立完成',
                  'J5': '2026-12-05T12:00:00+08:00', 'I9': '接受',
                  'J9': 'Synthetic test fixture; never actual human evidence'})
    for col in 'DEFGH':
        cells[col + '9'] = 4
    return book


def materials(data):
    return {m['id']: m for m in data['materials']}


def jsonl(path, records):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    return path


def test_packet_revision_integrity_and_holdout_isolation():
    manifest = read(PACKET / 'manifest.json')
    sources = read(PACKET / 'source-snapshots.json')
    assert manifest['candidate_count'] == 30
    assert set(manifest['by_domain'].values()) == {10}
    assert manifest['declared_source_groups'] == 18
    assert manifest['human_reviews'] == manifest['human_accepted'] == 0
    assert manifest['independent_sample_count'] is None
    assert len({e['id'] for e in manifest['entries']}) == 30
    for e in manifest['entries']:
        q = read(ROOT / e['source_path'])
        old = sources['questions'][q['id']]
        assert e['split'] == q['split'] == old['split'] == 'train'
        assert q['source_group'] == old['source_group'] == e['source_group']
        assert question_hash(q) == q['content_sha256'] == e['question_sha256']
        assert question_hash(old) == old['content_sha256'] == e['source_sha256']
        assert e['source_sha256'] != e['question_sha256']
        rubric = read(PACKET / e['family'] / e['domain_id'] / 'rubric.json')
        assert digest(rubric) == e['rubric_sha256']
    heldout = hashlib.sha256()
    for p in sorted((ROOT / '02_questions').glob('*/*/questions/*.json')):
        if read(p)['split'] in {'val', 'test'}:
            heldout.update(p.relative_to(ROOT).as_posix().encode() + b'\0' + p.read_bytes().replace(b'\r\n', b'\n'))
    assert heldout.hexdigest() == sources['heldout_sha256'] == manifest['heldout_sha256']


def test_holdout_digest_handles_checkout_newlines_but_detects_content_changes(tmp_path):
    path = tmp_path / '02_questions/writing/fixture/questions/fixture-001.json'
    path.parent.mkdir(parents=True)
    lf = b'{\n  "split": "test",\n  "prompt": "original"\n}\n'
    path.write_bytes(lf)
    expected = heldout_digest(tmp_path)
    path.write_bytes(lf.replace(b'\n', b'\r\n'))
    assert heldout_digest(tmp_path) == expected
    path.write_bytes(lf.replace(b'original', b'changed'))
    assert heldout_digest(tmp_path) != expected


@pytest.mark.parametrize('slot', ['A', 'B'])
def test_blank_templates_cannot_be_imported_as_human_evidence(slot, pilot, tmp_path):
    root, _ = pilot
    for suffix in ('xlsx', 'jsonl'):
        with pytest.raises(Invalid):
            export_reviews(root, PACKET / 'forms' / f'reviewer-{slot}.{suffix}',
                           tmp_path / f'blank-{suffix}', independent_confirmed=True)
        assert not (tmp_path / f'blank-{suffix}').exists()


@pytest.mark.parametrize('slot', ['A', 'B'])
def test_partial_filled_workbook_binds_to_id_not_position(slot, pilot):
    _, data = pilot
    book = filled_book(slot)
    records = records_from_workbook(book, materials(data))
    assert len(records) == 1
    assert records[0]['question_id'] == book['审核']['cells']['B9']
    review_validate(records[0], materials(data)[records[0]['question_id']]['question'])
    if slot == 'B':
        assert records[0]['question_id'] == 'proactive-speaking-030'


def test_multiple_located_issues_and_low_score_acceptance(pilot):
    _, data = pilot
    book = filled_book()
    book['审核']['cells'].update({'I9': '修订', 'D9': 2})
    book['问题定位']['cells'].update({'C9': 'prompt', 'D9': 'Unicode 字符数', 'E9': 'Synthetic test issue',
                                     'B39': 'fiction-001', 'C39': 'prompt', 'D39': '十岁', 'E39': 'Bad quote fixture'})
    records = records_from_workbook(book, materials(data))
    assert len(records[0]['issues']) == 2
    q = materials(data)['fiction-001']['question']
    with pytest.raises(Invalid, match='quote'):
        review_validate(records[0], q)
    records[0]['issues'][1]['quote'] = '社区修理角'
    review_validate(records[0], q)
    records[0]['decision'] = 'accept'
    with pytest.raises(Invalid, match='serious quality issue'):
        review_validate(records[0], q)


@pytest.mark.parametrize('mutation', ['duplicate', 'changed_material', 'formula', 'unconfirmed'])
def test_workbook_integrity_failures_are_rejected(mutation, pilot):
    _, data = pilot
    book = filled_book()
    if mutation == 'duplicate':
        book['审核']['cells']['B10'] = book['审核']['cells']['B9']
    elif mutation == 'changed_material':
        book['题目材料']['cells']['D9'] += ' changed'
    elif mutation == 'formula':
        book['审核']['formulas'].add('D9')
    else:
        book['审核']['cells']['C6'] = None
    with pytest.raises(Invalid):
        records_from_workbook(book, materials(data))


def test_export_prevalidates_all_rows_and_never_overwrites(pilot, tmp_path):
    root, data = pilot
    record = records_from_workbook(filled_book(), materials(data))[0]
    second = copy.deepcopy(record)
    second.update(question_id='fiction-002', question_sha256=materials(data)['fiction-002']['question_sha256'])
    second['ratings']['clarity'] = 0
    source = jsonl(tmp_path / 'filled.jsonl', [record, second])
    output = tmp_path / 'export'
    with pytest.raises(Invalid):
        export_reviews(root, source, output, independent_confirmed=True)
    assert not output.exists()
    jsonl(source, [record])
    result = export_reviews(root, source, output, independent_confirmed=True)
    assert result['reviews_exported'] == 1 and not result['canonical_ledger_updated']
    assert read(output / 'fiction-001-review.json') == record
    with pytest.raises(Invalid, match='new directory'):
        export_reviews(root, source, output, independent_confirmed=True)
    assert not list((root / '03_curation').glob('*/*/reviews/*.json'))


def test_export_cannot_bypass_canonical_ledger(pilot, tmp_path):
    root, data = pilot
    record = records_from_workbook(filled_book(), materials(data))[0]
    source = jsonl(tmp_path / 'filled.jsonl', [record])
    output = root / '03_curation/writing/fiction/reviews'
    with pytest.raises(Invalid, match='outside 03_curation'):
        export_reviews(root, source, output, independent_confirmed=True)
    assert not output.exists()


@pytest.mark.parametrize('target', ['question', 'rubric'])
def test_stale_question_or_rubric_cannot_receive_review(target, pilot, tmp_path):
    root, data = pilot
    record = records_from_workbook(filled_book(), materials(data))[0]
    source = jsonl(tmp_path / 'stale.jsonl', [record])
    if target == 'question':
        path = root / materials(data)['fiction-001']['source_path']
        q = read(path)
        q['prompt'] += ' updated'
        q['content_sha256'] = question_hash(q)
        write(path, q)
    else:
        path = root / PILOT_REL / 'writing/fiction/rubric.json'
        rubric = read(path)
        rubric['dimensions'][0]['weight'] = 0.9
        write(path, rubric)
    with pytest.raises(Invalid, match='revision changed'):
        prepare_records(root, source, independent_confirmed=True)


def test_author_notes_are_separate_from_review_materials():
    notes = read(PACKET / 'ai-precheck.json')
    assert len(notes) == 30
    sources = read(PACKET / 'source-snapshots.json')['questions']
    for n in notes:
        assert n['reviewer_kind'] == 'model' and n['independent'] is False and n['api_call'] is False
        assert n['source_issue']['quote'] in sources[n['question_id']]['prompt']
    reviewer_data = (PACKET / 'reviewer-data.json').read_text(encoding='utf-8')
    assert 'proposed_response_check' not in reviewer_data
    assert 'allowed_actions' not in reviewer_data
