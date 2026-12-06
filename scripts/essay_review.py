"""Build a ten-essay curation worksheet or validate a returned draft; never accept data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from build_public_collection import ROOT, load_records
from chinese_text import ENGINE, display_card

PACK = Path('03_curation/collections/public-001/essay-review')
SCHEMA = 'essay-curation/1'
REVIEW_SCHEMA = 'essay-curation/2'
ORDER = ['beiying', 'luohuasheng', 'fujino', 'congcong', 'green', 'hetang',
         'achang', 'wuchang', 'fan', 'qinhuai']
FIELDS = {'id', 'snapshot_sha256', 'source_check', 'quality_score', 'input_fairness',
          'decision', 'evidence_quote', 'reason'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def normalize(value):
    return re.sub(r'\s+', '', unicodedata.normalize('NFC', value))


def make_pack(root=ROOT):
    records, _ = load_records(root)
    by_id = {r['id']: r for r in records}
    cards = []
    for name in ORDER:
        r = by_id['pub-essay-' + name]
        if r['status'] != 'pilot' or r['quality_selection']['tier'] != 'quality_candidate':
            raise ValueError('Essay is no longer eligible for this worksheet: ' + r['id'])
        card = {k: r[k] for k in ('id', 'title', 'source', 'reference', 'selection',
                                   'quality_selection', 'rubric', 'prompt_text', 'reference_text')}
        card['snapshot_sha256'] = sha(card)
        cards.append(card)
    data = {'schema': SCHEMA, 'pack_id': 'public-001-essay-review',
            'purpose': 'source_and_brief_curation_not_blind_judging',
            'criteria_version': 1, 'cards': cards,
            'source_groups': sorted({r['source']['source_group'] for r in cards})}
    data['pack_sha256'] = sha(data)
    return data


def make_presentation(pack):
    view = {'schema': 'essay-presentation/1', 'source_pack_sha256': pack['pack_sha256'],
            'engine': ENGINE, 'language': 'zh-Hans',
            'cards': [display_card(r) for r in pack['cards']]}
    view['presentation_sha256'] = sha(view)
    return view


def blank_review(pack):
    return {'schema': REVIEW_SCHEMA, 'pack_id': pack['pack_id'], 'pack_sha256': pack['pack_sha256'],
            'presentation_sha256': make_presentation(pack)['presentation_sha256'],
            'general_feedback': '',
            'reviewer_alias': '', 'human_attestation': False,
            'rows': [{'id': r['id'], 'snapshot_sha256': r['snapshot_sha256'],
                      'source_check': '', 'quality_score': None, 'input_fairness': '',
                      'decision': '', 'evidence_quote': '', 'reason': ''} for r in pack['cards']]}


def row_problems(row, card, displayed=None):
    problems = []
    for field, name in [('source_check', '来源核验'), ('quality_score', '作品质量'),
                        ('input_fairness', '提示词公平性'), ('decision', '处理意见')]:
        if not row[field]:
            problems.append('未填写' + name)
    quote = normalize(row['evidence_quote'])
    haystacks = [normalize(card['reference_text']), normalize(card['prompt_text'])]
    if displayed:
        haystacks += [normalize(displayed['reference_text']), normalize(displayed['prompt_text'])]
    if len(quote) < 4 or not any(quote in text for text in haystacks):
        problems.append('请引用至少四个字的原文或提示词片段；可用本页简体呈现')
    if len(row['reason'].strip()) < 4:
        problems.append('请填写具体理由')
    if row['decision'] == 'keep' and (row['source_check'] != 'verified'
                                      or row['input_fairness'] != 'pass'
                                      or (row['quality_score'] or 0) < 4):
        problems.append('保留候选需来源已核对、质量至少4分且提示词公平')
    return problems


def validate_review(review, pack, require_complete=False):
    expected = blank_review(pack)
    legacy = isinstance(review, dict) and review.get('schema') == SCHEMA
    keys = set(expected) - ({'presentation_sha256', 'general_feedback'} if legacy else set())
    if not isinstance(review, dict) or set(review) != keys:
        raise ValueError('Unexpected review fields')
    if review['schema'] not in (SCHEMA, REVIEW_SCHEMA):
        raise ValueError('Unexpected review schema')
    for key in ('pack_id', 'pack_sha256'):
        if review[key] != expected[key]:
            raise ValueError('Review version differs from current worksheet: ' + key)
    if not legacy:
        if review['presentation_sha256'] != expected['presentation_sha256']:
            raise ValueError('Simplified presentation version differs')
        if not isinstance(review['general_feedback'], str) or len(review['general_feedback']) > 20000:
            raise ValueError('Invalid general feedback')
    if not isinstance(review['reviewer_alias'], str) or len(review['reviewer_alias']) > 100:
        raise ValueError('Invalid reviewer alias')
    if type(review['human_attestation']) is not bool:
        raise ValueError('Human attestation must be an explicit boolean')
    if not isinstance(review['rows'], list) or len(review['rows']) != len(pack['cards']):
        raise ValueError('Expected exactly ten unique worksheet rows')
    by_id = {r['id']: r for r in pack['cards']}
    views = {} if legacy else {r['id']: r for r in make_presentation(pack)['cards']}
    seen, completed, pending = set(), [], []
    enums = {'source_check': ('', 'verified', 'uncertain'),
             'input_fairness': ('', 'pass', 'revise', 'uncertain'),
             'decision': ('', 'keep', 'revise', 'exclude')}
    for row in review['rows']:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError('Unexpected row fields')
        rid = row['id']
        if not isinstance(rid, str) or rid not in by_id or rid in seen:
            raise ValueError('Unknown or duplicate essay ID')
        seen.add(rid)
        if row['snapshot_sha256'] != by_id[rid]['snapshot_sha256']:
            raise ValueError('Essay changed since review: ' + rid)
        for field, values in enums.items():
            if row[field] not in values:
                raise ValueError('Invalid value: ' + field)
        score = row['quality_score']
        if score is not None and (type(score) is not int or not 1 <= score <= 5):
            raise ValueError('Quality score must be an integer from 1 to 5')
        for field in ('evidence_quote', 'reason'):
            if not isinstance(row[field], str) or len(row[field]) > 20000:
                raise ValueError('Invalid review text: ' + field)
        problems = row_problems(row, by_id[rid], views.get(rid))
        if problems:
            pending.append({'id': rid, 'missing_or_invalid': problems})
        else:
            completed.append(rid)
    identity_ready = bool(review['reviewer_alias'].strip()) and review['human_attestation']
    if require_complete and (pending or not identity_ready):
        raise ValueError('Complete all ten rows, identify reviewer, and attest human review')
    return {'valid_draft': True, 'complete_rows': len(completed), 'pending_rows': pending,
            'presentation_verified': not legacy,
            'identity_declared': identity_ready, 'independently_verified_human_reviews': 0,
            'formal_accepted': 0,
            'note': 'Format check only; coordinator must verify reviewer identity and resolve disagreements.'}


def migrate_review(review, pack):
    """Keep legacy choices as a draft; a reviewer must attest the new presentation."""
    validate_review(review, pack)
    if review['schema'] == REVIEW_SCHEMA:
        return json.loads(json.dumps(review))
    draft = blank_review(pack)
    draft['reviewer_alias'] = review['reviewer_alias']
    draft['rows'] = json.loads(json.dumps(review['rows']))
    return draft


def build(root=ROOT):
    pack = make_pack(root)
    presentation = make_presentation(pack)
    folder = root / PACK
    folder.mkdir(parents=True, exist_ok=True)
    template = (root / 'scripts/essay_review.template.html').read_text(encoding='utf-8')
    if template.count('__ESSAY_REVIEW_DATA__') != 1 or template.count('__ESSAY_PRESENTATION__') != 1:
        raise ValueError('Expected one source marker and one presentation marker')
    encoded = canonical(pack).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    view_json = canonical(presentation).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    for filename, value in [('pack.json', pack), ('presentation.json', presentation),
                            ('blank-review.json', blank_review(pack))]:
        (folder / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8', newline='\n')
    (folder / 'index.html').write_text(template.replace('__ESSAY_REVIEW_DATA__', encoded)
                                      .replace('__ESSAY_PRESENTATION__', view_json),
                                      encoding='utf-8', newline='\n')
    return {'cards': len(pack['cards']), 'source_groups': len(pack['source_groups']),
            'human_reviews': 0, 'path': str(folder / 'index.html')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('build')
    check = sub.add_parser('validate-review')
    check.add_argument('review', type=Path)
    check.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    try:
        result = build() if args.command == 'build' else validate_review(
            json.loads(args.review.read_text(encoding='utf-8-sig')), make_pack(), args.require_complete)
    except (ValueError, KeyError, TypeError) as error:
        parser.exit(2, 'Cannot validate worksheet: ' + str(error) + '\n')
    print(json.dumps(result, ensure_ascii=False))
